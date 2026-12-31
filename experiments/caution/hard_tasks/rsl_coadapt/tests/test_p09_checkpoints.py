import copy
import warnings

import torch
from helpers_hidden import NoiseEnv, make_runner, record_noise, scorer_cfg, train_cfg


def probe(scorer):
    x = torch.randn(30, 4, 7, generator=torch.Generator().manual_seed(2))
    return torch.cat((scorer.score(x), scorer.held_out_score(x).flatten()))


def everything(runner):
    alg = runner.alg
    return {"scores": probe(alg.scorer), "actor": torch.cat([p.detach().flatten() for p in alg.actor.parameters()]), "critic": torch.cat([p.detach().flatten() for p in alg.critic.parameters()]),
            "normalizer": torch.cat((alg.scorer.normalizer.mean.flatten(), alg.scorer.normalizer.std.flatten())), "buffer": alg.scorer.buffer.windows.flatten()}


def settings(reference):
    return train_cfg(scorer_cfg(reference, num_held_out=2, state_normalization=True, buffer_size=150, weight=2.0,
                                weight_schedule={"mode": "linear", "initial_step": 10, "final_step": 40, "final_value": 0.2}))


def test_resumed_run_equals_uninterrupted_run(tmp_path):
    env = NoiseEnv(period=6)                               # every episode ends with the rollout, so a resumed run misses nothing
    cfg = settings(record_noise(tmp_path / "ref"))
    runner = make_runner(env, cfg)
    runner.learn(3)
    runner.save(str(tmp_path / "model.pt"))
    env_later = copy.deepcopy(env)
    torch.manual_seed(77)
    runner.learn(4)
    other = make_runner(env_later, cfg, seed=5)
    other.load(str(tmp_path / "model.pt"))
    torch.manual_seed(77)
    other.learn(4)
    a, b = everything(runner), everything(other)
    for key in a:
        assert a[key].shape == b[key].shape and torch.allclose(a[key], b[key], atol=1e-5), key


def test_choosing_what_to_load(tmp_path):
    cfg = settings(record_noise(tmp_path / "ref"))
    runner = make_runner(NoiseEnv(), cfg)
    runner.learn(2)
    runner.save(str(tmp_path / "model.pt"))
    saved = everything(runner)
    other = make_runner(NoiseEnv(), cfg, seed=5)
    fresh = everything(other)
    other.load(str(tmp_path / "model.pt"), load_cfg={"actor": True})
    now = everything(other)
    assert torch.equal(now["scores"], fresh["scores"]) and torch.equal(now["actor"], saved["actor"])
    other = make_runner(NoiseEnv(), cfg, seed=5)
    other.load(str(tmp_path / "model.pt"), load_cfg={"scorer": True})
    now = everything(other)
    assert torch.allclose(now["scores"], saved["scores"]) and torch.equal(now["buffer"], saved["buffer"]) and torch.equal(now["actor"], fresh["actor"])


def test_checkpoint_without_a_scorer(tmp_path):
    reference = record_noise(tmp_path / "ref")
    plain = make_runner(NoiseEnv(), train_cfg(None))
    plain.learn(1)
    plain.save(str(tmp_path / "plain.pt"))
    runner = make_runner(NoiseEnv(), settings(reference), seed=5)
    fresh = everything(runner)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        runner.load(str(tmp_path / "plain.pt"))
    assert any("scorer" in str(w.message).lower() for w in caught)
    now = everything(runner)
    assert torch.equal(now["scores"], fresh["scores"]) and not torch.equal(now["actor"], fresh["actor"])
    runner.learn(1)
