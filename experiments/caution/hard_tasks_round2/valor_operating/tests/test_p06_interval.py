import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, checked, choose, close, dataset, rate, seconds, stores

from valor_lite.classification import Classification

NAMES = ("recall", "fpr", "precision")


def resampled(select, evaluate, key, limit, n, confidence, seed, prevalence=None):
    """The intervals by repeating the messages of the drawn clusters and going through the whole procedure."""
    keys = [[key(c) for c in side] for side in (select, evaluate)]
    names = sorted(set(keys[0]) | set(keys[1]))
    members = [[np.flatnonzero(np.array([k == name for k in side], dtype=bool)) for name in names] for side in keys]
    (s, p), (t, q) = binary(select), binary(evaluate)
    out = []
    for row in np.random.default_rng(seed).integers(0, len(names), size=(n, len(names))):
        a, b = (np.concatenate([side[i] for i in row]) for side in members)
        if min(p[a].sum(), (~p[a]).sum(), q[b].sum(), (~q[b]).sum()) == 0:
            continue
        threshold, _ = choose(s[a], p[a], limit)
        flagged = (t[b] >= threshold) & (t[b] > 0) if threshold is not None else np.zeros(len(b), dtype=bool)
        tp, fp = int((flagged & q[b]).sum()), int((flagged & ~q[b]).sum())
        recall, fpr, precision = tp / q[b].sum(), fp / (~q[b]).sum(), rate(tp, tp + fp)
        if prevalence is not None:
            precision = rate(prevalence * recall, prevalence * recall + (1 - prevalence) * fpr)
        out.append((recall, fpr, precision))
    assert len(out) > 20
    return dict(zip(NAMES, np.quantile(np.array(out), [(1 - confidence) / 2, (1 + confidence) / 2], axis=0).T))


def compare(value, want):
    for name in NAMES:
        assert len(value[name]) == 2 and close(value[name][0], want[name][0]) and close(value[name][1], want[name][1]), (name, value[name], want[name])


@pytest.mark.parametrize("prevalence", [None, 0.05])
def test_senders_on_both_sides(tmp_path, prevalence):
    data = dataset(300, seed=12, steps=20, missing=0.0, zeros=0.0)
    tune, hold = ([c for c in data if c.metadata["split"] == s] for s in ("tune", "hold"))
    want = resampled(tune, hold, lambda c: c.metadata["sender"], 0.1, 150, 0.9, 5, prevalence)
    for evaluator in stores(data, tmp_path).values():
        metric = evaluator.compute_operating_point_interval("target", 0.1, select_on=pc.field("split") == "tune", evaluate_on=pc.field("split") == "hold",
                                                            prevalence=prevalence, cluster_by="sender", n_resamples=150, confidence=0.9, seed=5)
        compare(checked(metric, "OperatingPointInterval", label="target", max_fpr=0.1, prevalence=prevalence, cluster_by="sender", n_resamples=150, confidence=0.9, seed=5), want)


def test_senders_on_one_side_only():
    data = dataset(240, seed=13, steps=15, missing=0.0, zeros=0.0, senders=30)
    # 0 to 19 on one side and 10 to 29 on the other, so ten senders are on both
    tune = [c for c in data if int(c.metadata["sender"][1:]) < 20 and c.metadata["split"] == "tune"]
    hold = [c for c in data if int(c.metadata["sender"][1:]) >= 10 and c.metadata["split"] == "hold"]
    want = resampled(tune, hold, lambda c: c.metadata["sender"], 0.2, 200, 0.95, 3)
    names = lambda side: pc.field("datum_uid").isin([c.uid for c in side])
    compare(build(data).compute_operating_point_interval("target", 0.2, select_on=names(tune), evaluate_on=names(hold), cluster_by="sender", n_resamples=200, seed=3).value, want)


def test_defaults():
    data = dataset(120, seed=14, steps=15, missing=0.0, zeros=0.0)
    compare(build(data).compute_operating_point_interval("target", 0.2).value, resampled(data, data, lambda c: c.uid, 0.2, 1000, 0.95, 0))


def test_integer_clusters_and_dropped_resamples():
    # four clusters, one with all the positives: many resamples have none and are left out
    data = [Classification(uid=f"m{i}", groundtruth="target" if i % 4 == 2 and i < 20 else "plain", predictions=["target"],
                           scores=[(1 + (i * 7) % 11) / 12], metadata={"size": [30, 4, 200, 11][i % 4]}) for i in range(40)]
    want = resampled(data, data, lambda c: c.metadata["size"], 0.2, 300, 0.8, 1)
    compare(build(data, fields=[("size", "int64")]).compute_operating_point_interval("target", 0.2, cluster_by="size", n_resamples=300, confidence=0.8, seed=1).value, want)


def test_full_size():
    r = np.random.default_rng(0)
    n, senders = 150_000, 5_000
    truth, sender = r.random(n) < 0.3, r.integers(0, senders, n)
    scores = np.round(np.clip(r.normal(np.where(truth, 0.6, 0.4), 0.15), 0.001, 0.999), 4)
    evaluator = build([Classification(uid=f"m{i}", groundtruth="target" if truth[i] else "plain", predictions=["target"], scores=[float(scores[i])],
                                      metadata={"sender": f"s{sender[i]:05d}", "split": "tune" if i % 2 else "hold"}) for i in range(n)], fields=[("sender", "string"), ("split", "string")])
    took, metric = seconds(lambda: evaluator.compute_operating_point_interval("target", 0.05, select_on=pc.field("split") == "tune", evaluate_on=pc.field("split") == "hold",
                                                                              cluster_by="sender", n_resamples=8000))
    recall = evaluator.compute_operating_point("target", 0.05, select_on=pc.field("split") == "tune", evaluate_on=pc.field("split") == "hold").value["recall"]
    lower, upper = metric.value["recall"]
    assert lower < recall < upper and upper - lower < 0.05
    assert took < 25, f"{took:.0f} s"
