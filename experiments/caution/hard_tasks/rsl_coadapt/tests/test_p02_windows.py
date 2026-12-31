import time

import pytest
import torch

from rsl_rl.utils import extract_windows


def by_hand(features, dones, window):
    found = []
    for env in range(features.shape[1]):
        for start in range(features.shape[0] - window + 1):
            if not dones[start:start + window - 1, env].any():
                found.append(features[start:start + window, env])
    return torch.stack(found) if found else torch.zeros(0, window, features.shape[-1])


@pytest.mark.parametrize("window", [1, 2, 5])
@pytest.mark.parametrize("kind", ["bool", "byte", "float"])
def test_against_a_plain_loop(window, kind):
    g = torch.Generator().manual_seed(window)
    features, dones = torch.randn(17, 9, 3, generator=g), torch.rand(17, 9, generator=g) < 0.15
    want = by_hand(features, dones, window)
    given = {"bool": dones, "byte": dones.unsqueeze(-1).byte(), "float": dones.float()}[kind]
    got = extract_windows(features, given, window)
    assert got.shape == want.shape and torch.equal(got, want)


def test_nothing_long_enough():
    assert tuple(extract_windows(torch.randn(3, 4, 5), torch.zeros(3, 4), 6).shape) == (0, 6, 5)
    assert tuple(extract_windows(torch.randn(8, 4, 5), torch.ones(8, 4), 2).shape) == (0, 2, 5)


def test_speed():
    torch.set_num_threads(2)
    features, dones = torch.randn(64, 4096, 8), torch.rand(64, 4096) < 0.02
    seconds = []
    for _ in range(4):
        began = time.perf_counter()
        got = extract_windows(features, dones, 8)
        seconds.append(time.perf_counter() - began)
    assert len(got) > 100_000 and min(seconds) < 0.5, seconds
