import torch

import helpers_hidden as h


def script(steps=5, envs=4):
    dones = torch.zeros(steps, envs)
    dones[2, 1] = 1
    return h.Script(torch.arange(steps * envs).float().view(steps, envs) / 7, dones)


def test_scorer_is_called_once_per_step_with_the_step_and_scores_are_stored():
    env = script()
    alg = h.build_alg(env, h.train_cfg(5, h.scorer_cfg(func="helpers_hidden:recording_score")))
    h.CALLS.clear()
    env.rollout(alg, 0, 5)
    assert len(h.CALLS) == 5
    for t, (obs, actions, next_obs) in enumerate(h.CALLS):
        assert torch.equal(obs["policy"], env.features[t])
        assert torch.equal(next_obs["policy"], env.features[t + 1])
        assert torch.allclose(actions, alg.storage.actions[t])
    expected = env.scores + 0.5 * env.features[:5, :, 0]
    assert alg.storage.scores.shape == alg.storage.rewards.shape == (5, 4, 1)
    assert torch.allclose(alg.storage.scores[..., 0], expected)


def test_callable_is_accepted_and_time_outs_do_not_change_the_stored_scores():
    env = script()
    env.time_outs = env.dones.clone()
    alg = h.build_alg(env, h.train_cfg(5, h.scorer_cfg(func=h.meta_score)))
    env.rollout(alg, 0, 5)
    assert torch.allclose(alg.storage.scores[..., 0], env.scores)


def test_score_critic_reads_its_own_set_or_the_critics_groups():
    env = h.Env([4, 5])
    groups = {"actor": ["policy"], "critic": ["policy", "extra"]}
    alg = h.build_alg(env, h.train_cfg(4, h.scorer_cfg(), obs_groups=groups))
    assert alg.score_critic(env.get_observations()).shape == (2, 1)
    assert list(alg.score_critic.obs_groups) == ["policy", "extra"]
    alg = h.build_alg(env, h.train_cfg(4, h.scorer_cfg(), obs_groups=groups | {"score_critic": ["meta"]}))
    assert list(alg.score_critic.obs_groups) == ["meta"]
