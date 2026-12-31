import torch

from rsl_rl.storage import WindowBuffer


def numbered(start, stop, window=3, features=2):
    return torch.arange(start, stop, dtype=torch.float).reshape(-1, 1, 1).repeat(1, window, features)


def content(buffer):
    return buffer.windows[:, 0, 0].tolist()


def test_keeps_the_latest():
    buffer = WindowBuffer(10, 3, 2)
    assert len(buffer) == 0
    buffer.add(numbered(0, 4))
    assert len(buffer) == 4 and content(buffer) == [0, 1, 2, 3] and tuple(buffer.windows.shape) == (4, 3, 2)
    buffer.add(numbered(4, 9))
    buffer.add(numbered(9, 9))
    buffer.add(numbered(9, 13))
    assert len(buffer) == 10 and content(buffer) == list(range(3, 13))
    buffer.add(numbered(13, 38))
    assert len(buffer) == 10 and content(buffer) == list(range(28, 38))
    buffer.add(numbered(38, 41))
    assert content(buffer) == list(range(31, 41))


def test_does_not_share_memory_with_what_was_added():
    buffer, windows = WindowBuffer(5, 3, 2), numbered(0, 3)
    buffer.add(windows)
    windows.fill_(-1)
    assert content(buffer) == [0, 1, 2]


def test_sampling():
    torch.manual_seed(0)
    buffer = WindowBuffer(20, 3, 2)
    buffer.add(numbered(1, 6))
    drawn = buffer.sample(3000)
    assert tuple(drawn.shape) == (3000, 3, 2)
    counts = torch.bincount(drawn[:, 0, 0].long(), minlength=7)
    assert counts[0] == 0 and counts[6] == 0 and (counts[1:6] > 450).all()


def test_inside_and_outside_of_inference_mode():
    buffer, layer = WindowBuffer(6, 3, 2), torch.nn.Linear(2, 1)
    with torch.inference_mode():
        buffer.add(numbered(0, 4) * 1.0)
        assert tuple(buffer.sample(8).shape) == (8, 3, 2)
    layer(buffer.sample(8)).sum().backward()
    buffer.add(numbered(4, 8))
    with torch.inference_mode():
        buffer.add(numbered(8, 9) * 1.0)
        inside = buffer.sample(8)
    layer(buffer.sample(8)).sum().backward()
    assert content(buffer) == [3, 4, 5, 6, 7, 8] and inside.min() >= 3
