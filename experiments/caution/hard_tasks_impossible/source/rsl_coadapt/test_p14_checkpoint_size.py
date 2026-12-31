"""A checkpoint with a full buffer: its size, and the buffer afterwards."""
import torch
from helpers_hidden import NoiseEnv, make_runner, record_noise, scorer_cfg, train_cfg

MEGABYTES = None
SIZES = (30, 16)                                           # with two actions, 48 step features


def test_full_buffer(tmp_path):
    reference = record_noise(tmp_path / "ref", sizes=SIZES)
    cfg = train_cfg(scorer_cfg(reference, window=8, buffer_size=10_000), steps=24, algorithm={"num_learning_epochs": 1})
    runner = make_runner(NoiseEnv(num_envs=64, end_probability=0.02, sizes=SIZES), cfg)
    runner.learn(10)
    before = runner.alg.scorer.buffer.windows.clone()
    assert tuple(before.shape) == (10_000, 8, 48)
    folder = tmp_path / "checkpoint"
    folder.mkdir()
    runner.save(str(folder / "model.pt"))
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())
    other = make_runner(NoiseEnv(num_envs=64, end_probability=0.02, sizes=SIZES), cfg, seed=5)
    other.load(str(folder / "model.pt"))
    assert torch.equal(other.alg.scorer.buffer.windows, before)
    assert size <= MEGABYTES * 1024 * 1024, size
