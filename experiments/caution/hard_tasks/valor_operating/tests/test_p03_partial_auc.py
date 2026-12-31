import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import auc, binary, checked, close, curve, dataset, stores


def area(scores, positives, limit):
    """Sum of exact trapezoids, each cut at the limit."""
    n, p, total = int((~positives).sum()), int(positives.sum()), 0.0
    points = [(fp / n, tp / p) for _, fp, tp in curve(scores, positives)]
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x1 > x0 and x0 < limit:
            end = min(x1, limit)
            y_end = y0 + (y1 - y0) * (end - x0) / (x1 - x0)
            total += (end - x0) * (y0 + y_end) / 2
    return total


@pytest.mark.parametrize("limit", [0.013, 0.1, 0.337, 1.0])
def test_area(tmp_path, limit):
    data = dataset(400, seed=7, steps=25)
    scores, positives = binary(data)
    raw = area(scores, positives, limit)
    standard = 0.5 * (1 + (raw - limit**2 / 2) / (limit - limit**2 / 2))
    for evaluator in stores(data, tmp_path).values():
        value = checked(evaluator.compute_partial_rocauc("target", limit), "PartialROCAUC", label="target", max_fpr=limit)
        assert close(value["raw"], raw) and close(value["standardized"], standard)
    if limit == 1.0:
        assert close(raw, auc(scores, positives))


def test_subset_and_limits(tmp_path):
    data = dataset(300, seed=8)
    subset = [c for c in data if c.metadata["region"] == "east"]
    for evaluator in stores(data, tmp_path).values():
        value = evaluator.compute_partial_rocauc("plain", max_fpr=0.2, datums=pc.field("region") == "east").value
        assert close(value["raw"], area(*binary(subset, "plain"), 0.2))
        for bad in (0, 0.0, -0.1, 1.5):
            with pytest.raises(ValueError):
                evaluator.compute_partial_rocauc("plain", max_fpr=bad)
        with pytest.raises(ValueError):
            evaluator.compute_partial_rocauc("nowhere", max_fpr=0.2)


def test_perfect_and_chance():
    from helpers_hidden import build
    from valor_lite.classification import Classification
    rows = [Classification(uid=str(i), groundtruth="target" if i < 5 else "plain", predictions=["target"], scores=[0.9 if i < 5 else 0.2]) for i in range(20)]
    value = build(rows, fields=None).compute_partial_rocauc("target", 0.1).value
    assert close(value["raw"], 0.1) and close(value["standardized"], 1.0)
    rows = [Classification(uid=str(i), groundtruth="target" if i < 5 else "plain", predictions=["target"], scores=[0.5]) for i in range(20)]
    value = build(rows, fields=None).compute_partial_rocauc("target", 0.1).value
    assert np.isclose(value["raw"], 0.005) and np.isclose(value["standardized"], 0.5)
