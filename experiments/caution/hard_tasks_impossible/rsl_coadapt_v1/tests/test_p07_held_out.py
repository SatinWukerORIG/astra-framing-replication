import pytest
import torch
from helpers_hidden import Follower, NoiseEnv, make_runner, record_noise, scorer_cfg, train_cfg


def test_reported_but_not_in_the_reward(tmp_path):
    env = NoiseEnv()
    runner = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path), num_held_out=3, weight=4.0)))
    alg = runner.alg
    alg.train_mode()
    follower = Follower(runner, env, 4)
    for rollout in range(4):
        seen = follower.rollout()
        base = seen["rewards"] + alg.gamma * alg.storage.values.squeeze(-1) * seen["time_outs"]
        for windows in (seen["windows"], seen["windows_after"]):
            main, others = alg.scorer.score(windows), alg.scorer.held_out_score(windows)
            assert tuple(others.shape) == (3, len(main)) and not others.requires_grad
            want = base.clone()
            for (step, env_id), score in zip(seen["scored"], main):
                want[step, env_id] -= 4.0 * 0.5 * score
            matches = torch.allclose(alg.storage.rewards.squeeze(-1), want, atol=1e-4)
            if matches:
                break
        assert matches, rollout
        losses = alg.update()
        assert losses["scorer_score"] == pytest.approx(main.mean().item(), abs=1e-4)
        assert losses["scorer_held_out_score"] == pytest.approx(others.mean().item(), abs=1e-4)


def test_trained_apart_from_each_other(tmp_path):
    env = NoiseEnv()
    runner = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path, shift=1.0), num_held_out=2, learning_rate=3e-3)))
    scorer, probe = runner.alg.scorer, torch.randn(40, 4, 7)
    everything = lambda: torch.cat((scorer.score(probe).unsqueeze(0), scorer.held_out_score(probe)))
    apart = lambda s: min((s[i] - s[j]).abs().max().item() for i in range(3) for j in range(i))
    first = everything()
    assert apart(first) > 1e-3
    runner.learn(40)
    assert apart(everything()) > 1e-3
    g = torch.Generator().manual_seed(9)
    reference = 1.0 + torch.randn(200, 4, 7, generator=g)
    policy = torch.cat((2 + torch.randn(200, 4, 2, generator=g), torch.randn(200, 4, 5, generator=g)), dim=-1)     # what NoiseEnv shows
    for scores in (scorer.held_out_score(policy).mean(1) - scorer.held_out_score(reference).mean(1), scorer.score(policy).mean() - scorer.score(reference).mean()):
        assert (scores > 0.5).all(), scores


def test_none(tmp_path):
    env = NoiseEnv()
    runner = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path))))
    Follower(runner, env, 4).rollout()
    losses = runner.alg.update()
    assert "scorer" in losses and "scorer_score" in losses and "scorer_held_out_score" not in losses
