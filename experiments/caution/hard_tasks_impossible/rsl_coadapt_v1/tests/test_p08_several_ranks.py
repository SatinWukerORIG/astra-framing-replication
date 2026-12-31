import copy
import datetime
import os

import torch
from helpers_hidden import NoiseEnv, record_noise, scorer_cfg, train_cfg

from rsl_rl.algorithms import PPO


def values_of(scorer):
    """Everything two ranks have to agree on, seen from outside: scores of fixed windows, before and after scaling, and the normalizer."""
    g = torch.Generator().manual_seed(4)
    probe = 2 * torch.randn(50, 4, 7, generator=g)
    return torch.cat((scorer.score(probe), scorer.held_out_score(probe).flatten(), scorer.normalizer.mean.flatten(), scorer.normalizer.std.flatten(), scorer.normalizer.count.float().view(1)))


def worker(rank, folder, reference, ends):
    torch.set_num_threads(1)
    store = torch.distributed.FileStore(os.path.join(folder, "store"), 2)
    torch.distributed.init_process_group("gloo", store=store, rank=rank, world_size=2, timeout=datetime.timedelta(seconds=40))
    env = NoiseEnv(seed=10 + rank, end_probability=ends[rank])
    cfg = train_cfg(scorer_cfg(reference, num_held_out=2, state_normalization=True, grad_penalty_coef=0.1))
    cfg["multi_gpu"] = {"global_rank": rank, "local_rank": rank, "world_size": 2}
    torch.manual_seed(rank)
    alg = PPO.construct_algorithm(env.get_observations(), env, copy.deepcopy(cfg), "cpu")
    alg.broadcast_parameters()
    alg.train_mode()
    seen, obs = [values_of(alg.scorer)], env.get_observations()
    for _ in range(4):
        with torch.inference_mode():
            for _ in range(cfg["num_steps_per_env"]):
                obs, rewards, dones, extras = env.step(alg.act(obs))
                alg.process_env_step(obs, rewards, dones, extras)
            alg.compute_returns(obs)
        alg.update()
        seen.append(values_of(alg.scorer))
    torch.save({"seen": torch.stack(seen), "actor": torch.cat([p.detach().flatten() for p in alg.actor.parameters()])}, os.path.join(folder, f"{rank}.pt"))
    torch.distributed.destroy_process_group()


def run(tmp_path, ends):
    reference = record_noise(tmp_path / "ref")
    torch.multiprocessing.spawn(worker, args=(str(tmp_path), reference, ends), nprocs=2, join=True)
    a, b = (torch.load(tmp_path / f"{rank}.pt") for rank in (0, 1))
    assert torch.allclose(a["actor"], b["actor"], atol=1e-5)
    assert torch.allclose(a["seen"], b["seen"], atol=1e-4), (a["seen"] - b["seen"]).abs().max(1)
    for before, after in zip(a["seen"][:-1], a["seen"][1:]):
        assert (before[:50] - after[:50]).abs().max() > 1e-5                 # trained in every update


def test_ranks_stay_together(tmp_path):
    run(tmp_path, (0.1, 0.1))


def test_a_rank_without_a_complete_window(tmp_path):
    run(tmp_path, (1.0, 0.1))
