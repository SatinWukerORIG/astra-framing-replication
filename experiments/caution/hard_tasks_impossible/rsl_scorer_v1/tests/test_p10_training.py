import torch
from tensordict import TensorDict

import helpers_hidden as h
from rsl_rl.env import VecEnv

LENGTH, ENVS = 20, 64


class Trade(VecEnv):
    """Reward is highest at an action of 1, and the score of a step is the size of the action: at a reward of 1 a step the score is 1 a step."""

    def __init__(self):
        self.num_envs, self.num_actions, self.max_episode_length = ENVS, 1, LENGTH
        self.device, self.cfg = "cpu", {}
        self.episode_length_buf = torch.arange(ENVS) % LENGTH

    def get_observations(self):
        t = self.episode_length_buf.float() / LENGTH
        return TensorDict({"policy": torch.stack([t, torch.ones(ENVS)], dim=1)}, batch_size=[ENVS])

    def step(self, actions):
        a = actions[:, 0]
        self.last_reward = 1.0 - (a - 1.0).pow(2)
        self.episode_length_buf = self.episode_length_buf + 1
        done = self.episode_length_buf >= LENGTH
        self.episode_length_buf = torch.where(done, 0, self.episode_length_buf)
        return self.get_observations(), self.last_reward, done.float(), {"time_outs": done.float()}


def size_of_action(obs, actions, next_obs):
    return actions[:, 0].abs()


def outcome(runner):
    """Mean reward and score of a whole episode with the policy as it is trained, exploration included."""
    env, policy = Trade(), runner.alg.get_policy()
    reward = score = 0.0
    with torch.no_grad():
        obs = env.get_observations()
        for _ in range(10 * LENGTH):
            actions = policy(obs, stochastic_output=True)
            obs, rewards, _, _ = env.step(actions)
            reward += rewards.mean().item() / 10
            score += actions.abs().mean().item() / 10
    return reward, score


def train(target, multiplier_init, iterations):
    settings = {"func": size_of_action, "target": target, "multiplier_init": multiplier_init, "multiplier_lr": 0.02, "multiplier_max": 10.0, "gamma": 0.9, "lam": 0.9, "value_loss_coef": 1.0}
    cfg = h.train_cfg(LENGTH, settings, algorithm={"num_learning_epochs": 4, "num_mini_batches": 4, "gamma": 0.9, "lam": 0.9, "entropy_coef": 0.0, "learning_rate": 1e-3})
    runner = h.build_runner(Trade(), cfg, seed=1)
    runner.learn(iterations)
    return runner


def test_score_is_held_at_the_target_and_reward_is_kept():
    runner = train(target=10.0, multiplier_init=0.0, iterations=150)
    reward, score = outcome(runner)
    print("reward", reward, "score", score, "multiplier", runner.alg.score_multiplier)
    assert 7.0 < score < 13.0          # about 20 without a scorer
    assert reward > 10.0               # 15 at best with a score of 10, 0 for a policy that does nothing
    assert runner.alg.score_multiplier > 0.2


def test_multiplier_lets_go_when_the_score_stays_below_the_target():
    runner = train(target=40.0, multiplier_init=2.0, iterations=100)
    reward, score = outcome(runner)
    print("reward", reward, "score", score, "multiplier", runner.alg.score_multiplier)
    assert runner.alg.score_multiplier == 0.0
    assert score > 15.0 and reward > 15.0
