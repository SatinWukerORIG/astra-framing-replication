import math

import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, checked, close, dataset, stores

from valor_lite.classification import Classification


def expected(scores, positives, n_bins):
    bins, ece, mce = [], 0.0, 0.0
    for i in range(n_bins):
        low, high = i / n_bins, (i + 1) / n_bins
        inside = (scores > low + 1e-12) & (scores <= high + 1e-12)
        if i == 0:
            inside |= scores == 0
        if inside.any():
            mean, share = float(scores[inside].mean()), float(positives[inside].mean())
            bins.append((low, high, int(inside.sum()), mean, share))
            ece += inside.sum() / len(scores) * abs(mean - share)
            mce = max(mce, abs(mean - share))
    return bins, ece, mce, float(((scores - positives) ** 2).mean())


def compare(value, scores, positives, n_bins):
    bins, ece, mce, brier = expected(scores, positives, n_bins)
    assert len(value["bins"]) == len(bins)
    for got, want in zip(value["bins"], bins):
        for key, number in zip(("lower", "upper", "count", "mean_score", "positive_rate"), want):
            assert close(got[key], number), (key, got[key], number)
    assert close(value["ece"], ece) and close(value["mce"], mce) and close(value["brier"], brier)


def smooth(seed):
    """Scores that never sit on the edge of a bin, apart from exact zeros."""
    data = dataset(400, seed=seed)
    for i, c in enumerate(data):
        c.scores = [s if s == 0 else min(0.999, s * 0.93 + 0.0007 * math.sqrt(2 + i % 13)) for s in c.scores]
    return data


@pytest.mark.parametrize("n_bins", [15, 4])
def test_every_store(tmp_path, n_bins):
    data = smooth(15)
    for evaluator in stores(data, tmp_path).values():
        compare(checked(evaluator.compute_calibration("target", n_bins=n_bins), "Calibration", label="target", n_bins=n_bins), *binary(data), n_bins)


def test_subset_and_default(tmp_path):
    data = smooth(16)
    subset = [c for c in data if c.metadata["size"] == 1]
    for evaluator in stores(data, tmp_path).values():
        compare(evaluator.compute_calibration("misc", datums=pc.field("size") == 1).value, *binary(subset, "misc"), 15)


def rows(items):
    return build([Classification(uid=f"m{i}", groundtruth="target" if p else "plain", predictions=["target"], scores=[s]) for i, (p, s) in enumerate(items)], fields=None)


def test_edges_belong_to_the_lower_bin():
    items = [(0, 0.0), (0, 0.25), (1, 0.5), (1, 0.500001), (1, 1.0), (0, 0.1)]
    value = rows(items).compute_calibration("target", n_bins=4).value
    assert [(b["lower"], b["upper"], b["count"]) for b in value["bins"]] == [(0.0, 0.25, 3), (0.25, 0.5, 1), (0.5, 0.75, 1), (0.75, 1.0, 1)]
    compare(value, np.array([s for _, s in items]), np.array([p == 1 for p, _ in items]), 4)


def test_scores_outside_the_range():
    with pytest.raises(ValueError):
        rows([(1, 1.2), (0, 0.3)]).compute_calibration("target")
