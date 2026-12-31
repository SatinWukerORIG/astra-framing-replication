import copy

import pytest
import torch

import helpers_hidden as h


@pytest.mark.parametrize("kinds", [("gru", "gru", "gru"), ("mlp", "mlp", "lstm"), ("lstm", "mlp", "mlp"), ("mlp", "gru", "lstm")], ids="-".join)
def test_values_and_updates_use_the_right_hidden_states(kinds):
    """With a learning rate of 0 the update recomputes exactly the stored values, if every trajectory starts from its own hidden state."""
    torch.manual_seed(2)
    steps, envs = 6, 4
    dones = torch.zeros(3 * steps, envs)
    dones[2, 0] = dones[4, 0] = dones[3, 1] = dones[7, 2] = dones[9, 0] = dones[11, 1] = dones[13, 3] = 1
    env = h.Script(torch.rand(3 * steps, envs) * 3, dones, time_outs=dones, seed=4)
    alg = h.build_alg(env, h.train_cfg(steps, h.scorer_cfg(), kinds=kinds, algorithm={"schedule": "fixed", "learning_rate": 0.0}))
    critic = copy.deepcopy(alg.score_critic)
    critic.reset()
    for start in range(0, 3 * steps, steps):
        env.rollout(alg, start, steps)
        with torch.no_grad():
            for t in range(steps):
                assert torch.allclose(alg.storage.score_values[t], critic(env.obs(start + t)), atol=1e-5), f"stored score value of step {start + t}"
                critic.reset(env.dones[start + t])
        assert alg.storage.score_values.std() > 1e-3
        expected = (alg.storage.score_returns - alg.storage.score_values).pow(2).mean().item()
        assert alg.update()["score_value"] == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("kinds", [("gru", "gru", "gru"), ("mlp", "mlp", "gru")], ids="-".join)
def test_runner_trains_with_recurrent_models(kinds):
    runner = h.build_runner(h.Env([5, 7, 3, 4]), h.train_cfg(6, h.scorer_cfg(), kinds=kinds))
    before = h.weights(runner.alg.score_critic)
    runner.learn(3)
    after = h.weights(runner.alg.score_critic)
    assert all(torch.isfinite(v).all() for v in after.values())
    assert any(not torch.allclose(before[k], after[k], atol=1e-6) for k in before if k.startswith("rnn"))
