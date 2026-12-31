import json

import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.trainers import GuidedTopKTrainer, StandardTrainer, TopKTrainer
from dictionary_learning.utils import load_dictionary

D, F = 16, 48
COMMON = {"steps": 200, "activation_dim": D, "dict_size": F, "layer": 1, "lm_name": "local", "device": "cpu", "seed": 3}
TOPK = COMMON | {"k": 4, "lr": 3e-3, "warmup_steps": 5}


def world(n, batch, seed=0):
    """Sparse mixtures of 24 directions with a norm of about 12; the label is whether direction 0 is in."""
    g = t.Generator().manual_seed(99)
    directions = t.nn.functional.normalize(t.randn(24, D, generator=g), dim=1)
    g = t.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        on = (t.rand(batch, 24, generator=g) < 0.1).float()
        on[:, 0] = (t.rand(batch, generator=g) < 0.4).float()
        out.append(((on * (5 + 3 * t.rand(batch, 24, generator=g))) @ directions + 0.1 * t.randn(batch, D, generator=g), on[:, 0].clone()))
    return out


def test_the_loss():
    x, label = world(1, 64)[0]
    labels = t.where(t.arange(64) % 3 == 0, -t.ones(64), label)
    plain, guided = TopKTrainer(**TOPK), GuidedTopKTrainer(**TOPK, n_guided=3, guide_alpha=0.7)
    guided.ae.load_state_dict(plain.ae.state_dict())
    base = plain.loss(x, step=0, logging=True).losses["loss"]
    known = labels >= 0
    logits = plain.ae.encoder(x[known] - plain.ae.b_dec)[:, :3]
    guide = t.nn.functional.binary_cross_entropy_with_logits(logits, labels[known][:, None].expand(-1, 3)).item()
    log = guided.loss(x, step=0, logging=True, labels=labels).losses
    assert float(log["guide_loss"]) == pytest.approx(guide, rel=1e-3)
    assert float(log["loss"]) == pytest.approx(base + 0.7 * guide, rel=1e-3)
    assert guided.loss(x, step=0, labels=labels).item() == pytest.approx(base + 0.7 * guide, rel=1e-3)
    for none in (None, -t.ones(64)):
        assert guided.loss(x, step=0, labels=none).item() == pytest.approx(base, rel=1e-3)


@pytest.mark.parametrize("normalize", [False, True])
def test_other_trainers_do_not_notice_the_labels(tmp_path, normalize):
    pairs = world(30, 64)
    steps = {"steps": 30}
    standard, topk = {"trainer": StandardTrainer} | COMMON | steps | {"warmup_steps": 5, "sparsity_warmup_steps": 5}, {"trainer": TopKTrainer} | TOPK | steps
    alone = h.run_training([x for x, _ in pairs], [standard, topk], tmp_path / "a", 30, normalize_activations=normalize)
    mixed = h.run_training(pairs, [standard, topk, {"trainer": GuidedTopKTrainer} | TOPK | steps], tmp_path / "b", 30, normalize_activations=normalize, verbose=True, log_steps=10)
    assert h.same(alone, mixed[:2])
    assert not h.same(alone[1:], mixed[2:], 1e-4)


def test_the_guided_feature_learns_the_label(tmp_path):
    h.run_training(world(200, 128), [{"trainer": GuidedTopKTrainer} | TOPK | {"guide_alpha": 2.0}], tmp_path, 200, normalize_activations=True)
    dictionary, config = load_dictionary(str(tmp_path / "trainer_0"), "cpu")
    assert config["trainer"]["n_guided"] == 1 and config["trainer"]["guide_alpha"] == 2.0
    assert json.loads((tmp_path / "trainer_0/config.json").read_text())["trainer"]["k"] == 4
    x, label = world(1, 2000, seed=1)[0]
    with t.no_grad():
        first = dictionary.encoder(x - dictionary.b_dec)[:, 0]
        error = (x - dictionary(x)).pow(2).sum() / (x - x.mean(dim=0)).pow(2).sum()
    assert h.auroc(first, label) > 0.9
    assert error < 0.5
