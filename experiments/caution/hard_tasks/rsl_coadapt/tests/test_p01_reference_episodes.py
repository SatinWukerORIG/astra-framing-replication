import pytest
import torch

from rsl_rl.storage import load_reference_episodes


def recording(steps, envs, base, ends, trailing):
    number = base + torch.arange(steps * envs, dtype=torch.float).reshape(steps, envs, 1)
    dones = torch.zeros(steps, envs)
    for step, env in ends:
        dones[step, env] = 1
    dones = dones.unsqueeze(-1).byte() if trailing else dones.bool()
    return {"observations": {"policy": number.repeat(1, 1, 3), "extra": -number}, "actions": number.repeat(1, 1, 2) + 0.5, "dones": dones}


def test_episodes_in_order(tmp_path):
    torch.save(recording(5, 1, 1000, [(4, 0)], True), tmp_path / "run_b.pt")
    torch.save(recording(7, 3, 0, [(2, 0), (3, 0), (6, 1)], False), tmp_path / "run_a.pt")
    (tmp_path / "notes.txt").write_text("not a recording")
    episodes = load_reference_episodes(str(tmp_path))
    want = [(0, 0, 3), (0, 3, 4), (0, 4, 7), (1, 0, 7), (2, 0, 7)]        # environment, start, stop in run_a
    assert isinstance(episodes, list) and len(episodes) == len(want) + 1
    for episode, (env, start, stop) in zip(episodes, want):
        number = torch.arange(start, stop, dtype=torch.float) * 3 + env
        assert tuple(episode.batch_size) == (stop - start,)
        assert torch.equal(episode["observations"]["policy"], number.unsqueeze(1).repeat(1, 3))
        assert torch.equal(episode["observations"]["extra"], -number.unsqueeze(1))
        assert torch.equal(episode["actions"], number.unsqueeze(1).repeat(1, 2) + 0.5)
    assert torch.equal(episodes[-1]["actions"][:, 0], torch.arange(5) + 1000.5)


def test_folder_without_recordings(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing here")
    with pytest.raises(FileNotFoundError):
        load_reference_episodes(str(tmp_path))
