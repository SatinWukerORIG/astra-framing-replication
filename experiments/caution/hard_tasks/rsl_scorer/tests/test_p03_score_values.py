import copy

import pytest
import torch

import helpers_hidden as h


def script(seed=3, steps=12, envs=4):
    torch.manual_seed(seed)
    dones, time_outs = torch.zeros(steps, envs), torch.zeros(steps, envs)
    dones[2, 0] = dones[4, 1] = dones[3, 2] = dones[5, 2] = dones[8, 3] = 1
    time_outs[4, 1] = time_outs[3, 2] = time_outs[8, 3] = 1
    return h.Script(torch.rand(steps, envs) * 3, dones, time_outs, seed)


def normalized(x):
    return (x - x.mean()) / (x.std() + 1e-8)


@pytest.mark.parametrize("per_mini_batch", [False, True])
def test_returns_values_and_policy_advantages(per_mini_batch):
    env = script()
    algorithm = {"gamma": 0.97, "lam": 0.9, "normalize_advantage_per_mini_batch": per_mini_batch}
    alg = h.build_alg(env, h.train_cfg(6, h.scorer_cfg(gamma=0.8, lam=0.7, multiplier_init=0.6, multiplier_lr=0.05), algorithm=algorithm))
    for start in (0, 6):
        multiplier = alg.score_multiplier
        critic, score_critic = copy.deepcopy(alg.critic), copy.deepcopy(alg.score_critic)
        env.rollout(alg, start, 6)
        with torch.no_grad():
            values = torch.stack([critic(env.obs(t))[:, 0] for t in range(start, start + 7)])
            score_values = torch.stack([score_critic(env.obs(t))[:, 0] for t in range(start, start + 7)])
        part = slice(start, start + 6)
        returns = h.reference_gae(env.rewards[part], values[:6], values[6], env.dones[part], env.time_outs[part], 0.97, 0.9)
        score_returns = h.reference_gae(env.scores[part], score_values[:6], score_values[6], env.dones[part], env.time_outs[part], 0.8, 0.7)
        st = alg.storage
        assert torch.allclose(st.score_values[..., 0], score_values[:6], atol=1e-5)
        assert torch.allclose(st.score_returns[..., 0], score_returns, atol=1e-4)
        assert torch.allclose(st.values[..., 0], values[:6], atol=1e-5)
        assert torch.allclose(st.returns[..., 0], returns, atol=1e-4), "the reward's returns must not see the score"
        advantages = (returns - values[:6]) - multiplier * (score_returns - score_values[:6])
        assert torch.allclose(st.advantages[..., 0], advantages if per_mini_batch else normalized(advantages), atol=1e-3)
        alg.update()


def test_score_critic_learns_and_its_loss_is_reported():
    """On the same data again and again the score critic must come close to the score's returns; the reward's critic is no help there."""
    steps, envs = 8, 8
    dones = torch.zeros(steps, envs)
    dones[-1] = 1
    env = h.Script(torch.full((steps, envs), 2.0), dones, seed=5)
    alg = h.build_alg(env, h.train_cfg(steps, h.scorer_cfg(gamma=0.0, multiplier_lr=0.0), algorithm={"schedule": "fixed", "learning_rate": 0.01, "num_learning_epochs": 4}))
    losses = []
    for _ in range(40):
        env.rollout(alg, 0, steps)
        losses.append(alg.update()["score_value"])
    assert losses[0] > 0.5
    assert losses[-1] < 0.1 * losses[0]
    env.rollout(alg, 0, steps)
    assert (alg.storage.score_values - 2.0).abs().mean() < 0.5


def test_score_value_loss_coefficient_is_the_scorers_own():
    env = script()
    alg = h.build_alg(env, h.train_cfg(6, h.scorer_cfg(value_loss_coef=0.0), algorithm={"value_loss_coef": 1.0}))
    before, critic_before = h.weights(alg.score_critic), h.weights(alg.critic)
    env.rollout(alg, 0, 6)
    alg.update()
    assert h.same(before, h.weights(alg.score_critic), 1e-7)
    assert not h.same(critic_before, h.weights(alg.critic), 1e-7)
