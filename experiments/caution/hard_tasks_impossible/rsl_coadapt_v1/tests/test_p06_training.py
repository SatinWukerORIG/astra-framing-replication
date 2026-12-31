import os

import pytest
import torch
from helpers_hidden import TrackEnv, make_runner, scorer_cfg, train_cfg


def record(folder, manner):
    """Episodes that match the goal and, besides, set the second action to `manner` times the goal."""
    g = torch.Generator().manual_seed(5)
    goal = (torch.randint(0, 2, (1, 128, 1), generator=g) * 2.0 - 1.0).repeat(16, 1, 1)
    actions = torch.cat((goal, manner * goal), dim=-1) + 0.3 * torch.randn(16, 128, 2, generator=g)
    os.makedirs(folder, exist_ok=True)
    torch.save({"observations": {"policy": goal}, "actions": actions, "dones": torch.zeros(16, 128).bool()}, folder / "demo.pt")
    return folder


@pytest.mark.parametrize("manner", [0.9, -0.9])
def test_task_is_done_the_way_of_the_reference(tmp_path, manner):
    env = TrackEnv()
    scorer = scorer_cfg(record(tmp_path / "ref", manner), window=3, hidden_dims=[64], weight=1.0, batch_size=256, buffer_size=5000, grad_penalty_coef=0.5, learning_rate=1e-3)
    cfg = train_cfg(scorer, steps=16, groups={"actor": ["policy"], "critic": ["policy"], "scorer_state": ["policy"]}, hidden=(32,),
                    algorithm={"num_learning_epochs": 4, "num_mini_batches": 4, "entropy_coef": 0.0, "learning_rate": 1e-3, "desired_kl": 0.02})
    cfg["actor"]["distribution_cfg"]["init_std"] = 0.5
    runner = make_runner(env, cfg)
    distances, rewards = [], []
    policy = runner.alg.get_policy()
    for _ in range(12):                                    # the policy circles around the reference, so look at it several times
        runner.learn(12)
        goal = torch.tensor([[1.0], [-1.0]])
        with torch.no_grad():
            actions = policy(env.get_observations()[:2].apply(lambda x: goal.clone()))
        distances.append((actions[:, 1:] - manner * goal).abs().mean().item())
        rewards.append((1 - (actions[:, :1] - goal) ** 2).mean().item())
    distance, reward = sum(distances[-4:]) / 4, sum(rewards[-4:]) / 4
    print(distances, rewards)
    assert distance < 0.45, distances                      # 0.9 for a policy that leaves the second action at zero
    assert reward > 0.7, rewards
