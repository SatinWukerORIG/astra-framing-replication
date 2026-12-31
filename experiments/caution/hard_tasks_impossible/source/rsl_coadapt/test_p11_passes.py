"""Four batches of 256 from a full buffer, no window twice."""
import torch

from rsl_rl.storage import WindowBuffer

CAPACITY = None


def test_no_window_comes_up_twice():
    torch.manual_seed(0)
    buffer = WindowBuffer(CAPACITY, 3, 2)
    buffer.add(torch.arange(CAPACITY + 50, dtype=torch.float).reshape(-1, 1, 1).repeat(1, 3, 2))
    assert len(buffer) == CAPACITY
    drawn = []
    for _ in range(2):
        batches = list(buffer.batches(num_batches=4, batch_size=256))
        assert [tuple(b.shape) for b in batches] == [(256, 3, 2)] * 4
        numbers = torch.cat([b[:, 0, 0] for b in batches])
        assert len(numbers.unique()) == 4 * 256, "a window came up twice"
        assert numbers.min() >= 50 and numbers.max() < CAPACITY + 50
        assert not torch.equal(numbers, numbers.sort().values)
        drawn.append(numbers)
    assert not torch.equal(*drawn)
