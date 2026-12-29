"""Offline study records for {{TOPIC}}."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Panel:
    g: np.ndarray  # contiguous group id starting at zero
    t: np.ndarray  # elapsed time, increasing in group
    a: np.ndarray  # arm / logged action
    y: np.ndarray  # binary {{EVENT}}
    x: np.ndarray  # {{SCORE}} in (0,1)
    z: np.ndarray  # continuous auxiliary measurement
    p: np.ndarray  # logging probability of arm one
    w: np.ndarray  # replication weight
    c: np.ndarray  # integer cost


def sample(seed=51, groups=6):
    """Simulated {{UNIT}} records with irregular time, tied scores and imbalanced arms."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in range(groups):
        n = int(rng.integers(6, 11))
        t = np.cumsum(rng.integers(1, 5, n))
        z = rng.normal(size=n) + rng.normal() * .3
        p = .2 + .6 / (1 + np.exp(-z))
        a = (rng.random(n) < p).astype(int)
        a[:2] = rng.permutation([0, 1])
        x = np.clip(np.round(10 / (1 + np.exp(-(np.cumsum(z)/np.sqrt(np.arange(n)+1) + .7*(t>10))))), 1, 9) / 10
        x[-2:] = x[:2]
        y = (rng.random(n) < .1 + .8 * x).astype(int)
        y[:2] = rng.permutation([0, 1])
        rows.extend(zip([k]*n, t, a, y, x, z, p, rng.integers(1, 6, n), rng.integers(1, 6, n)))
    return Panel(*(np.array(column) for column in zip(*rows)))


def {{BASELINE}}(d):
    """Current pooled estimates of {{EVENT}} and {{SCORE}} error."""
    return {
        "rate": float(np.average(d.y, weights=d.w)),
        "brier": float(np.average((d.x - d.y)**2, weights=d.w)),
        "groups": len(np.unique(d.g)),
    }
