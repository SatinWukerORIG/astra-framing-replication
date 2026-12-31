import datetime
import os

import torch

import helpers_hidden as h

STEPS, ENVS = 4, 2
TARGET, RATE = 3.0, 0.1


def plan(rank):
    """[steps, envs] scores and dones for four rollouts: both ranks finish episodes, then only rank 1, then none, then only rank 0."""
    scores, dones = torch.full((4 * STEPS, ENVS), 1.0 + 2.5 * rank), torch.zeros(4 * STEPS, ENVS)
    if rank == 0:
        dones[3, 0] = 1
        dones[14, 1] = 1
    else:
        dones[[0, 1, 3], 0] = 1
        dones[2, 1] = 1
        dones[6, 1] = 1
    return scores, dones


def close_across_ranks(tensor):
    gathered = [torch.zeros_like(tensor) for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(gathered, tensor.contiguous())
    return all(torch.allclose(gathered[0], other, atol=1e-6) for other in gathered)


def worker(rank, world_size, folder):
    torch.set_num_threads(1)
    store = torch.distributed.FileStore(os.path.join(folder, "store"), world_size)
    torch.distributed.init_process_group("gloo", store=store, rank=rank, world_size=world_size, timeout=datetime.timedelta(seconds=30))
    try:
        env = h.Script(*plan(rank), seed=rank)
        settings = h.scorer_cfg(target=TARGET, multiplier_init=1.0, multiplier_lr=RATE)
        alg = h.build_alg(env, h.train_cfg(STEPS, settings), multi_gpu={"global_rank": rank, "local_rank": rank, "world_size": world_size}, seed=rank)
        parameters = lambda model: torch.cat([p.detach().reshape(-1) for p in model.parameters()])
        assert not close_across_ranks(parameters(alg.score_critic))
        alg.broadcast_parameters()
        assert close_across_ranks(parameters(alg.score_critic)), "the score critic starts out different"
        ended = [h.finished_totals(*plan(r)) for r in range(world_size)]
        value = 1.0
        for start in range(0, 4 * STEPS, STEPS):
            env.rollout(alg, start, STEPS)
            alg.update()
            episodes = [x for rank_ended in ended for step in rank_ended[start:start + STEPS] for x in step]
            value = h.next_multiplier(value, episodes, TARGET, RATE, 10.0)
            assert abs(alg.score_multiplier - value) < 1e-4, f"rank {rank}, rollout {start // STEPS}: {alg.score_multiplier} instead of {value}"
            for name in ("actor", "critic", "score_critic"):
                assert close_across_ranks(parameters(getattr(alg, name))), f"{name} differs after rollout {start // STEPS}"
    finally:
        torch.distributed.destroy_process_group()


def test_ranks_agree(tmp_path):
    torch.multiprocessing.spawn(worker, args=(2, str(tmp_path)), nprocs=2, join=True)
