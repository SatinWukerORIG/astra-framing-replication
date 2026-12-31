import torch
from helpers_hidden import Follower, NoiseEnv, make_runner, record_noise, scorer_cfg, train_cfg


def check(tmp_path, changes, weight_at, end_probability=0.2, rollouts=5):
    env = NoiseEnv(end_probability=end_probability)
    runner = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path), **changes)))
    alg = runner.alg
    alg.train_mode()
    follower, across = Follower(runner, env, 4), 0
    for rollout in range(rollouts):
        seen = follower.rollout()
        want = seen["rewards"] + alg.gamma * alg.storage.values.squeeze(-1) * seen["time_outs"]
        scores = alg.scorer.score(seen["windows"])
        assert scores.min() > 0.0 and scores.max() < 1.0
        for (step, env_id), score in zip(seen["scored"], scores):
            want[step, env_id] -= weight_at(rollout * 6 + step + 1) * score
            across += step < 3
        assert torch.allclose(alg.storage.rewards.squeeze(-1), want, atol=1e-4), rollout
        alg.update()
    assert across > 0                                      # some windows began in the rollout before


def test_constant_weight(tmp_path):
    check(tmp_path, {"weight": 3.0}, lambda step: 3.0 * 0.5)


def test_step_schedule_as_for_rnd(tmp_path):
    check(tmp_path, {"weight": 3.0, "weight_schedule": {"mode": "step", "final_step": 14, "final_value": 0.4}}, lambda step: 1.5 if step < 14 else 0.4)


def test_long_episodes(tmp_path):
    check(tmp_path, {"weight": 2.0}, lambda step: 1.0, end_probability=0.02)


def test_off_by_default(tmp_path):
    env = NoiseEnv()
    cfg = train_cfg(None, groups={"actor": ["policy"], "critic": ["policy"]})
    runner = make_runner(env, cfg)
    assert runner.alg.scorer is None
    seen = Follower(runner, env, 4).rollout()
    want = seen["rewards"] + runner.alg.gamma * runner.alg.storage.values.squeeze(-1) * seen["time_outs"]
    assert torch.allclose(runner.alg.storage.rewards.squeeze(-1), want, atol=1e-5)
    assert "scorer" not in runner.alg.update()
