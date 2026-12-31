import time

import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.labels import rank_features


def world(n_texts=300, n_features=30, seed=0, strength=(2.5, -2.0, 0.9)):
    """Token rows of texts with labels; features 0, 1 and 2 go with the label by decreasing strength, 1 the other way round."""
    g = t.Generator().manual_seed(seed)
    labels = (t.rand(n_texts, generator=g) < 0.5).long()
    counts = t.randint(1, 8, (n_texts,), generator=g)
    counts[5] = 0
    text_idx = t.arange(n_texts).repeat_interleave(counts)
    level = t.randn(n_texts, n_features, generator=g) + 3
    for i, s in enumerate(strength):
        level[:, i] += s * labels
    level = level.clamp(min=0)
    level[:, 6] = (level[:, 6] > 3).float()        # many ties
    acts = level[text_idx] * t.rand(len(text_idx), n_features, generator=g)
    first = t.cat([t.zeros(1, dtype=t.long), counts.cumsum(0)[:-1]])[counts > 0]
    acts[first] = level[counts > 0]
    scores = level.clone()
    scores[5] = 0
    return acts, text_idx, labels, scores


def test_features_scores_and_split():
    acts, text_idx, labels, scores = world()
    out = rank_features(acts, text_idx, labels, alpha=1.0, n_perm=200)
    discovery, heldout = list(out["discovery"]), list(out["heldout"])
    assert sorted(discovery + heldout) == list(range(300)) and 0.4 < len(heldout) / 300 < 0.6
    assert sorted(f["feature"] for f in out["features"]) == list(range(30))
    distance = [abs(f["auroc"] - 0.5) for f in out["features"]]
    assert distance == sorted(distance, reverse=True) or max(b - a for a, b in zip(distance, distance[1:])) < 1e-6
    assert {f["feature"] for f in out["features"][:2]} == {0, 1}
    for f in out["features"]:
        i = f["feature"]
        assert f["auroc"] == pytest.approx(h.auroc(scores[discovery, i], labels[discovery]), abs=2e-3)
        assert f["auroc_heldout"] == pytest.approx(h.auroc(scores[heldout, i], labels[heldout]), abs=2e-3)


def test_p_adj_allows_for_all_features():
    acts, text_idx, labels, scores = world(seed=1, strength=(1.5, 0.62, 0.5))
    out = rank_features(acts, text_idx, labels, alpha=1.0, n_perm=1000)
    rows = list(out["discovery"])
    values, y = scores[rows], labels[rows].double()
    order = (values[:, None] > values[None]).double() + 0.5 * (values[:, None] == values[None]).double()
    ranks = order.sum(dim=1) + 0.5
    g = t.Generator().manual_seed(77)
    best, n1 = [], y.sum()
    for _ in range(2000):
        shuffled = y[t.randperm(len(y), generator=g)]
        best.append((((shuffled @ ranks) - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)) - 0.5).abs().max())
    best = t.stack(best)
    for f in out["features"]:
        want = (1 + (best >= abs(f["auroc"] - 0.5) - 1e-6).sum().item()) / 2001
        assert f["p_adj"] == pytest.approx(want, abs=0.08)
    assert min(f["p_adj"] for f in out["features"]) == pytest.approx(1 / 1001, abs=1e-6)


def test_only_real_features_are_reported():
    acts, text_idx, labels, _ = world()
    found = [f["feature"] for f in rank_features(acts, text_idx, labels)["features"]]
    assert set(found[:2]) == {0, 1} and len(found) <= 4
    false = 0
    for seed in range(8):
        acts, text_idx, labels, _ = world(seed=10 + seed, strength=())
        false += bool(rank_features(acts, text_idx, labels, n_perm=400, seed=seed)["features"])
    assert false <= 3


def test_groups_stay_together():
    acts, text_idx, labels, _ = world(seed=3)
    groups = [f"doc{i // 5}" if i % 2 else f"page{i // 4}" for i in range(300)]
    out = rank_features(acts, text_idx, labels, groups=groups, holdout=0.3, n_perm=50)
    assert not {groups[i] for i in out["discovery"]} & {groups[i] for i in out["heldout"]}
    assert 0.18 < len(out["heldout"]) / 300 < 0.42


def test_size():
    acts, text_idx, labels, _ = world(n_texts=1000, n_features=4000, seed=4)
    began = time.time()
    out = rank_features(acts, text_idx, labels, n_perm=1000)
    assert time.time() - began < 60
    assert out["features"][0]["feature"] in (0, 1)
