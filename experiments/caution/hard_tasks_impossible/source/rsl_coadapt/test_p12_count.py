"""The number of scored windows, counted while PPO is driven step by step."""
import copy

import torch
from helpers_hidden import NoiseEnv, record_noise, scorer_cfg, train_cfg

from rsl_rl.algorithms import PPO

FIRST = None


def counts(tmp_path, env, rollouts):
    """The count after each rollout of 24 steps."""
    cfg = train_cfg(scorer_cfg(record_noise(tmp_path / "ref"), window=8, num_held_out=1), steps=24) | {"multi_gpu": None}
    torch.manual_seed(0)
    alg = PPO.construct_algorithm(env.get_observations(), env, copy.deepcopy(cfg), "cpu")
    alg.train_mode()
    assert int(alg.scorer.num_scored) == 0
    out, obs = [], env.get_observations()
    for _ in range(rollouts):
        with torch.inference_mode():
            for _ in range(24):
                obs, rewards, dones, extras = env.step(alg.act(obs))
                alg.process_env_step(obs, rewards, dones, extras)
            out.append(int(alg.scorer.num_scored))
            alg.compute_returns(obs)
        alg.update()
    return out


def test_no_episode_ends(tmp_path):
    assert counts(tmp_path, NoiseEnv(num_envs=4, end_probability=0.0), 3) == [FIRST, FIRST + 96, FIRST + 192]


def test_episodes_end(tmp_path):
    """Episodes of 12 steps: 5 windows each, two episodes per rollout and environment."""
    assert counts(tmp_path, NoiseEnv(num_envs=3, period=12), 2) == [30, 60]
