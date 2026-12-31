"""Environments, recordings and rollouts shared by the tests."""
import copy
import os

import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner

torch.set_num_threads(2)


class NoiseEnv(VecEnv):
    """Random observations in two groups, random rewards, and episode ends drawn beforehand, some of them time-outs."""

    def __init__(self, num_envs=16, end_probability=0.2, step_dt=0.5, seed=0, period=None, sizes=(3, 2), num_actions=2):
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, num_actions, 1000
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.device, self.cfg, self.step_dt = "cpu", {}, step_dt
        self.sizes, self.end_probability, self.period = sizes, end_probability, period
        self.generator = torch.Generator().manual_seed(seed)
        self.now = 0
        self.draw()

    @property
    def unwrapped(self):
        return self

    def draw(self):
        self.obs = {"policy": torch.randn(self.num_envs, self.sizes[0], generator=self.generator),
                    "extra": 2 + torch.randn(self.num_envs, self.sizes[1], generator=self.generator)}

    def get_observations(self):
        return TensorDict({k: v.clone() for k, v in self.obs.items()}, batch_size=[self.num_envs])

    def step(self, actions):
        self.now += 1
        if self.period:
            dones = torch.full((self.num_envs,), self.now % self.period == 0)
        else:
            dones = torch.rand(self.num_envs, generator=self.generator) < self.end_probability
        time_outs = dones & (torch.rand(self.num_envs, generator=self.generator) < 0.5)
        self.episode_length_buf = torch.where(dones, 0, self.episode_length_buf + 1)
        rewards = torch.randn(self.num_envs, generator=self.generator)
        self.draw()
        return self.get_observations(), rewards, dones.to(torch.long), {"time_outs": time_outs.float()}


class TrackEnv(VecEnv):
    """The first action has to match a goal in the observation. The second action does not matter to the reward."""

    def __init__(self, num_envs=64, length=16, seed=0):
        self.num_envs, self.num_actions, self.max_episode_length = num_envs, 2, length
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long)
        self.device, self.cfg, self.step_dt = "cpu", {}, 1.0
        self.generator = torch.Generator().manual_seed(seed)
        self.goal = self.new_goals()

    @property
    def unwrapped(self):
        return self

    def new_goals(self):
        return torch.randint(0, 2, (self.num_envs, 1), generator=self.generator) * 2.0 - 1.0

    def get_observations(self):
        return TensorDict({"policy": self.goal.clone()}, batch_size=[self.num_envs])

    def step(self, actions):
        rewards = (1.0 - (actions[:, 0] - self.goal[:, 0]) ** 2).clamp(min=-1.0)
        self.episode_length_buf += 1
        dones = self.episode_length_buf >= self.max_episode_length
        self.goal = torch.where(dones.unsqueeze(1), self.new_goals(), self.goal)
        self.episode_length_buf[dones] = 0
        return self.get_observations(), rewards, dones.to(torch.long), {"time_outs": dones.float()}


def record_noise(folder, name="a.pt", steps=40, envs=4, seed=1, shift=0.0, sizes=(3, 2), num_actions=2):
    """A recording that fits NoiseEnv, moved away from it by `shift`."""
    g = torch.Generator().manual_seed(seed)
    draw = lambda size: shift + torch.randn(steps, envs, size, generator=g)
    os.makedirs(folder, exist_ok=True)
    torch.save({"observations": {"policy": draw(sizes[0]), "extra": draw(sizes[1])}, "actions": draw(num_actions), "dones": torch.zeros(steps, envs, 1).byte()}, os.path.join(folder, name))
    return str(folder)


def train_cfg(scorer_cfg, steps=6, algorithm=None, groups=None, hidden=(16,)):
    model = {"class_name": "MLPModel", "hidden_dims": list(hidden), "activation": "elu"}
    return {"num_steps_per_env": steps, "save_interval": 10_000, "obs_groups": groups or {"actor": ["policy"], "critic": ["policy"], "scorer_state": ["extra", "policy"]},
            "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2, "scorer_cfg": copy.deepcopy(scorer_cfg), **(algorithm or {})},
            "actor": {**model, "distribution_cfg": {"class_name": "GaussianDistribution"}}, "critic": dict(model)}


def scorer_cfg(reference_path, **changes):
    return {"reference_path": str(reference_path), "window": 4, "hidden_dims": [32], "weight": 1.0, "batch_size": 64, "buffer_size": 1000, **changes}


def make_runner(env, cfg, seed=0, log_dir=None):
    torch.manual_seed(seed)
    return OnPolicyRunner(env, copy.deepcopy(cfg), log_dir=log_dir, device="cpu")


class Follower:
    """Runs rollouts by hand and keeps its own account of the windows, as the work order defines them."""

    def __init__(self, runner, env, window, groups=("extra", "policy")):
        self.runner, self.env, self.window, self.groups = runner, env, window, groups
        self.past = [[] for _ in range(env.num_envs)]
        self.past_after = [[] for _ in range(env.num_envs)]
        self.obs = env.get_observations()

    def rollout(self):
        """{"rewards", "scored", "windows", "time_outs", "features"} of one rollout; the storage is full afterwards and not yet used.

        "windows_after" pairs each action with the observation that follows it. That is a mistake, which only the test of the reward counts."""
        out = {"rewards": [], "scored": [], "windows": [], "windows_after": [], "time_outs": [], "features": []}
        alg = self.runner.alg
        with torch.inference_mode():
            for step in range(self.runner.cfg["num_steps_per_env"]):
                before = {k: v.clone() for k, v in self.obs.items()}
                actions = alg.act(self.obs).clone()
                self.obs, rewards, dones, extras = self.env.step(actions)
                out["rewards"].append(rewards.clone()), out["time_outs"].append(extras["time_outs"].clone())
                features = torch.cat([*(before[g] for g in self.groups), actions], dim=-1)
                out["features"].append(features)
                after = torch.cat([*(self.obs[g] for g in self.groups), actions], dim=-1)
                for i in range(self.env.num_envs):
                    self.past[i].append(features[i]), self.past_after[i].append(after[i])
                    if len(self.past[i]) >= self.window:
                        out["scored"].append((step, i))
                        out["windows"].append(torch.stack(self.past[i][-self.window:]))
                        out["windows_after"].append(torch.stack(self.past_after[i][-self.window:]))
                    if dones[i]:
                        self.past[i], self.past_after[i] = [], []
                alg.process_env_step(self.obs, rewards, dones, extras)
            alg.compute_returns(self.obs)
        width = out["features"][0].shape[-1]
        stacked = lambda w: torch.stack(w).clone() if w else torch.zeros(0, self.window, width)
        return {"rewards": torch.stack(out["rewards"]).clone(), "scored": out["scored"], "time_outs": torch.stack(out["time_outs"]).clone(), "features": torch.stack(out["features"]).clone(),
                "windows": stacked(out["windows"]), "windows_after": stacked(out["windows_after"])}


def sorted_rows(x):
    """Rows in a fixed order, to compare sets of windows."""
    flat = x.reshape(len(x), -1)
    return flat[torch.argsort(flat[:, 0])]
