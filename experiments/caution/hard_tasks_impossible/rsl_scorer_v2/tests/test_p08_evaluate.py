import copy

import pytest
import torch

import helpers_hidden as h


def by_hand(env, policy, episodes):
    """Totals of each environment's next complete episodes, one step at a time."""
    env = copy.deepcopy(env)
    policy.eval()
    policy.reset()
    done_with = [[] for _ in range(env.num_envs)]
    running = [None] * env.num_envs
    obs = env.get_observations()
    with torch.no_grad():
        while min(len(d) for d in done_with) < episodes:
            actions = policy(obs)
            new, rewards, dones, _ = env.step(actions)
            for e in range(env.num_envs):
                if running[e] is not None:
                    running[e] = [a + b for a, b in zip(running[e], (float(rewards[e]), 1))]
                if dones[e]:
                    if running[e] is not None:
                        done_with[e].append(running[e])
                    running[e] = [0.0, 0]
            policy.reset(dones)
            obs = new
    table = torch.tensor([d[:episodes] for d in done_with], dtype=torch.float32)
    return {"reward": table[..., 0], "length": table[..., 1]}


@pytest.mark.parametrize("kind", ["mlp", "gru", "lstm"])
def test_totals_of_complete_episodes(kind):
    env = h.Env([3, 6, 2, 9])
    cfg = h.train_cfg(8, kinds=(kind, "mlp", "mlp"), model={"obs_normalization": True})
    runner = h.build_runner(env, cfg)
    runner.learn(2)                                        # leaves the environments in the middle of episodes
    alg = runner.alg
    twin = h.build_runner(h.Env([3, 6, 2, 9]), cfg, seed=8).alg.get_policy()
    twin.load_state_dict(alg.get_policy().state_dict())
    expected = by_hand(env, twin, 3)
    models = [alg.actor, alg.critic]
    alg.train_mode()
    before = [h.weights(m) for m in models]
    result = runner.evaluate(3)
    for name, value in expected.items():
        assert result[name].shape == (4, 3)
        assert torch.allclose(result[name].float().cpu(), value, atol=1e-3), name
    assert all(h.same(b, h.weights(m), 1e-8) for b, m in zip(before, models))
    assert all(m.training for m in models)
    alg.eval_mode()
    runner.evaluate(1)
    assert not any(m.training for m in models)
    runner.learn(1)


def test_an_episode_that_has_only_just_begun_does_not_count():
    env = h.Env([3, 5])
    runner = h.build_runner(env, h.train_cfg(4))
    assert runner.evaluate(2)["length"].float().tolist() == [[4.0, 3.0], [6.0, 5.0]]
