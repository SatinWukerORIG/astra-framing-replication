"""Shared by the hidden tests: a deterministic environment, scripted data for driving PPO directly, and brute-force references."""
import copy

import torch
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import LogWriter

CALLS, LOG = [], {}


class Recorder(LogWriter):
    """Keeps what is logged in LOG: {tag: {step: value}}."""

    def __init__(self, log_dir, **_):
        pass

    def add_scalar(self, tag, scalar_value, global_step):
        LOG.setdefault(tag, {})[global_step] = float(scalar_value)


def meta_score(obs, actions, next_obs):
    """The score is written in the observation that comes back."""
    return next_obs["meta"][:, 0].clone()


def recording_score(obs, actions, next_obs):
    CALLS.append((obs.clone(), actions.clone(), next_obs.clone()))
    return next_obs["meta"][:, 0] + 0.5 * obs["policy"][:, 0]


class Env(VecEnv):
    """No randomness: the observation follows from the environment's index, its episode, its step and the last action."""

    def __init__(self, lengths, time_outs=True, device="cpu"):
        self.lengths = torch.tensor(lengths)
        self.num_envs, self.num_actions, self.max_episode_length = len(lengths), 2, int(max(lengths)) + 1
        self.device, self.cfg, self.with_time_outs = device, {}, time_outs
        self.episode_length_buf = torch.zeros(self.num_envs, dtype=torch.long)
        self.episode = torch.zeros(self.num_envs, dtype=torch.long)
        self.last = torch.zeros(self.num_envs, 2)

    def _length(self):
        return self.lengths + self.episode % 2                  # every second episode is one step longer

    def get_observations(self):
        index, t = torch.arange(self.num_envs).float(), self.episode_length_buf.float()
        policy = torch.stack([torch.sin(index + t), torch.cos(0.7 * t + self.episode.float()), self.last[:, 0], self.last[:, 1]], dim=1)
        meta = torch.stack([1.0 + 0.1 * index + 0.2 * t, torch.ones(self.num_envs)], dim=1)
        return TensorDict({"policy": policy, "meta": meta, "extra": torch.cat([policy, meta], dim=1)}, batch_size=[self.num_envs])

    def step(self, actions):
        actions = actions.detach().clone()
        rewards = 1.0 - (actions[:, 0] - 0.5).pow(2) + 0.1 * torch.sin(self.episode_length_buf.float())
        self.episode_length_buf = self.episode_length_buf + 1
        self.last = actions.clamp(-2, 2)
        done = self.episode_length_buf >= self._length()
        self.episode = self.episode + done.long()
        self.episode_length_buf = torch.where(done, 0, self.episode_length_buf)
        self.last = torch.where(done[:, None], 0.0, self.last)
        extras = {"time_outs": done.float() if self.with_time_outs else torch.zeros(self.num_envs)}
        return self.get_observations(), rewards, done.float(), extras


class FixedLengthEnv(Env):
    def _length(self):
        return self.lengths


def model_cfg(kind="mlp", actor=False, **more):
    cfg = {"class_name": "MLPModel" if kind == "mlp" else "RNNModel", "hidden_dims": [16], "activation": "elu", **more}
    if kind != "mlp":
        cfg |= {"rnn_type": kind, "rnn_hidden_dim": 8, "rnn_num_layers": 1}
    if actor:
        cfg["distribution_cfg"] = {"class_name": "GaussianDistribution", "init_std": 0.5}
    return cfg


def scorer_cfg(**more):
    return {"func": meta_score, "target": 3.0, "multiplier_init": 0.5, "multiplier_lr": 0.1, "multiplier_max": 10.0, "gamma": 0.9, "lam": 0.8, "value_loss_coef": 1.0} | more


def train_cfg(steps, scorer=None, kinds=("mlp", "mlp", "mlp"), algorithm=None, obs_groups=None, model=None, **more):
    model = model or {}
    cfg = {"num_steps_per_env": steps, "save_interval": 1000, "obs_groups": obs_groups or {"actor": ["policy"], "critic": ["policy"]},
           "algorithm": {"class_name": "PPO", "num_learning_epochs": 2, "num_mini_batches": 2, **(algorithm or {})},
           "actor": model_cfg(kinds[0], actor=True, **model), "critic": model_cfg(kinds[1], **model), **more}
    if scorer is not None:
        cfg["algorithm"]["scorer_cfg"] = scorer
        cfg["score_critic"] = model_cfg(kinds[2], **model)
    return copy.deepcopy(cfg)


def build_alg(env, cfg, multi_gpu=None, seed=0):
    """As OnPolicyRunner builds it."""
    torch.manual_seed(seed)
    alg = PPO.construct_algorithm(env.get_observations(), env, cfg | {"multi_gpu": multi_gpu}, "cpu")
    alg.train_mode()
    return alg


def build_runner(env, cfg, seed=0, log_dir=None):
    torch.manual_seed(seed)
    return OnPolicyRunner(env, cfg, log_dir=log_dir, device="cpu")


class Script:
    """Data for driving PPO without a runner: what the environment would answer, fixed beforehand. `scores` and `dones` are [steps, envs]."""

    def __init__(self, scores, dones, time_outs=None, seed=0):
        generator = torch.Generator().manual_seed(seed)
        self.scores, self.dones = scores.float(), dones.float()
        self.steps, self.num_envs = scores.shape
        self.num_actions, self.device, self.cfg = 2, "cpu", {}
        self.time_outs = torch.zeros_like(self.dones) if time_outs is None else time_outs.float()
        self.rewards = torch.randn(self.steps, self.num_envs, generator=generator)
        self.features = torch.randn(self.steps + 1, self.num_envs, 4, generator=generator)

    def obs(self, step):
        meta = torch.zeros(self.num_envs, 2)
        if step > 0:
            meta[:, 0] = self.scores[step - 1]
        return TensorDict({"policy": self.features[step].clone(), "meta": meta}, batch_size=[self.num_envs])

    def get_observations(self):
        return self.obs(0)

    def rollout(self, alg, start, steps):
        """Collect `steps` steps from `start` and compute the returns, as OnPolicyRunner.learn does."""
        with torch.inference_mode():
            for step in range(start, start + steps):
                alg.act(self.obs(step))
                alg.process_env_step(self.obs(step + 1), self.rewards[step].clone(), self.dones[step].clone(), {"time_outs": self.time_outs[step].clone()})
            alg.compute_returns(self.obs(start + steps))


def reference_gae(rewards, values, last_values, dones, time_outs, gamma, lam):
    """Returns by the definition, one environment at a time. All arguments [steps, envs], last_values [envs]."""
    steps, envs = rewards.shape
    out = torch.zeros(steps, envs, dtype=torch.float64)
    for e in range(envs):
        for t in range(steps):
            total, weight = 0.0, 1.0
            for k in range(t, steps):
                reward = rewards[k, e] + gamma * values[k, e] * time_outs[k, e]
                following = 0.0 if dones[k, e] else gamma * (last_values[e] if k == steps - 1 else values[k + 1, e])
                total += weight * float(reward + following - values[k, e])
                if dones[k, e]:
                    break
                weight *= gamma * lam
            out[t, e] = total + float(values[t, e])
    return out.float()


def finished_totals(scores, dones):
    """For every step, the totals of the episodes that end there."""
    running, out = torch.zeros(scores.shape[1], dtype=torch.float64), []
    for t in range(scores.shape[0]):
        running += scores[t].double()
        ended = dones[t] > 0
        out.append(running[ended].tolist())
        running[ended] = 0
    return out


def next_multiplier(value, episodes, target, rate, highest):
    return value if not episodes else min(max(value + rate * (sum(episodes) / len(episodes) - target), 0.0), highest)


def weights(model):
    return {k: v.detach().clone().float() for k, v in model.state_dict().items()}


def same(a, b, tolerance=1e-5):
    return a.keys() == b.keys() and all(torch.allclose(a[k], b[k], atol=tolerance, rtol=1e-4) for k in a)
