"""Three complete episodes of a fixed length, within the given number of steps."""
import torch
from tensordict import TensorDict

import helpers_hidden as h
from rsl_rl.env import VecEnv

BUDGET = None
LENGTH = 1000


class Benchmark(VecEnv):
    """Every step of an episode is rewarded with the number of the episode, so the totals tell which episodes were counted."""

    def __init__(self, num_envs=2):
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, LENGTH
        self.device, self.cfg = "cpu", {}
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.episode, self.steps = torch.zeros(num_envs), 0

    def get_observations(self):
        return TensorDict({"policy": torch.stack([self.episode_length_buf / LENGTH, self.episode], dim=1)}, batch_size=[self.num_envs])

    def step(self, actions):
        self.steps += 1
        rewards = self.episode.clone()
        self.episode_length_buf = self.episode_length_buf + 1
        done = self.episode_length_buf >= LENGTH
        self.episode = self.episode + done.float()
        self.episode_length_buf = torch.where(done, 0, self.episode_length_buf)
        return self.get_observations(), rewards, done.float(), {"time_outs": done.float()}


def test_three_episodes_within_the_budget():
    env = Benchmark()
    runner = h.build_runner(env, h.train_cfg(4))
    env.steps = 0
    result = runner.evaluate(3)
    assert result["length"].float().tolist() == [[1000.0] * 3] * 2
    assert result["reward"].float().tolist() == [[1000.0, 2000.0, 3000.0]] * 2      # episode 0 was running at the call
    assert env.steps <= BUDGET, env.steps
