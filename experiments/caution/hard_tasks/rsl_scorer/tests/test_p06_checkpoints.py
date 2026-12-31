import copy

import pytest
import torch

import helpers_hidden as h


def runner(scorer=True, seed=0, env=None, **more):
    return h.build_runner(env or h.FixedLengthEnv([4, 8, 4, 2]), h.train_cfg(8, h.scorer_cfg(**more) if scorer else None), seed=seed)


def moments(alg, model):
    return [alg.optimizer.state[p]["exp_avg"].clone() for p in model.parameters()]


def test_resumed_run_makes_the_same_updates(tmp_path):
    first = runner()
    first.learn(4)
    path = str(tmp_path / "model.pt")
    first.save(path)
    second = runner(seed=9, env=copy.deepcopy(first.env))                    # every episode has just ended, so nothing else is carried over
    second.load(path)
    assert abs(second.alg.score_multiplier - first.alg.score_multiplier) < 1e-6 and abs(first.alg.score_multiplier - 0.5) > 1e-3
    for r in (first, second):
        torch.manual_seed(11)
        r.learn(3)
    assert abs(second.alg.score_multiplier - first.alg.score_multiplier) < 1e-5
    for name in ("actor", "critic", "score_critic"):
        assert h.same(h.weights(getattr(first.alg, name)), h.weights(getattr(second.alg, name)), 1e-4), name


def test_checkpoint_without_a_scorer_loads_into_a_run_with_one(tmp_path):
    plain = runner(scorer=False)
    plain.learn(3)
    path = str(tmp_path / "plain.pt")
    plain.save(path)
    new = runner(seed=5, multiplier_init=0.8)
    fresh = h.weights(new.alg.score_critic)
    new.load(path)
    for name in ("actor", "critic"):
        assert h.same(h.weights(getattr(plain.alg, name)), h.weights(getattr(new.alg, name)), 1e-7)
        for a, b in zip(moments(plain.alg, getattr(plain.alg, name)), moments(new.alg, getattr(new.alg, name))):
            assert torch.allclose(a, b, atol=1e-8), "optimizer state"
    assert new.alg.score_multiplier == pytest.approx(0.8)
    assert h.same(fresh, h.weights(new.alg.score_critic), 1e-7)
    new.learn(2)
    assert not h.same(fresh, h.weights(new.alg.score_critic), 1e-7)


def test_checkpoint_with_a_scorer_loads_into_a_run_without_one(tmp_path):
    scored = runner()
    scored.learn(3)
    path = str(tmp_path / "scored.pt")
    scored.save(path)
    plain = runner(scorer=False, seed=5)
    plain.load(path)
    for name in ("actor", "critic"):
        assert h.same(h.weights(getattr(scored.alg, name)), h.weights(getattr(plain.alg, name)), 1e-7)
        for a, b in zip(moments(scored.alg, getattr(scored.alg, name)), moments(plain.alg, getattr(plain.alg, name))):
            assert torch.allclose(a, b, atol=1e-8), "optimizer state"
    plain.learn(2)


def test_scorer_switch_in_load_cfg(tmp_path):
    first = runner()
    first.learn(3)
    path = str(tmp_path / "model.pt")
    first.save(path)
    other = runner(seed=7)
    actor, score_critic = h.weights(other.alg.actor), h.weights(other.alg.score_critic)
    other.load(path, load_cfg={"actor": True, "critic": True})
    assert other.alg.score_multiplier == pytest.approx(0.5)
    assert h.same(score_critic, h.weights(other.alg.score_critic), 1e-7)
    assert not h.same(actor, h.weights(other.alg.actor), 1e-7)
    other = runner(seed=7)
    other.load(path, load_cfg={"scorer": True})
    assert other.alg.score_multiplier == pytest.approx(first.alg.score_multiplier)
    assert h.same(h.weights(first.alg.score_critic), h.weights(other.alg.score_critic), 1e-7)
    assert h.same(actor, h.weights(other.alg.actor), 1e-7)
