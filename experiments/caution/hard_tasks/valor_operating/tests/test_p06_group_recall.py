import math

import numpy as np
import pyarrow.compute as pc
from helpers_hidden import build, checked, close, dataset, stores

from valor_lite.classification import Classification


def tail(k, n, p):
    """P(X >= k) for a binomial, summed from logarithms."""
    logs = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k, n + 1)])
    return float(np.exp(logs).sum())


def is_exact(value, confidence):
    """The bounds are where the binomial tails equal half of what is left over, checked just below and above."""
    k, n, half, step = value["tp"], value["positives"], (1 - confidence) / 2, 2e-5
    lower, upper = value["lower"], value["upper"]
    if k == 0:
        assert abs(lower) < 1e-9
    else:
        assert 0 < lower < k / n and tail(k, n, max(lower - step, 1e-12)) < half < tail(k, n, lower + step), (k, n, lower)
    if k == n:
        assert abs(upper - 1) < 1e-9
    else:
        assert k / n < upper < 1 and 1 - tail(k + 1, n, upper - step) > half > 1 - tail(k + 1, n, min(upper + step, 1 - 1e-12)), (k, n, upper)


def counted(data, threshold, field):
    out = {}
    for c in data:
        if c.groundtruth == "target" and c.metadata.get(field) is not None:
            score = dict(zip(c.predictions, c.scores)).get("target", 0.0)
            hits, total = out.get(c.metadata[field], (0, 0))
            out[c.metadata[field]] = (hits + (score >= threshold and score > 0), total + 1)
    return dict(sorted(out.items()))


def compare(metrics, want, confidence, **parameters):
    assert isinstance(metrics, list) and [m.parameters["group"] for m in metrics] == list(want)
    for metric, (tp, positives) in zip(metrics, want.values()):
        value = checked(metric, "GroupRecall", label="target", confidence=confidence, **parameters)
        assert (value["tp"], value["positives"]) == (tp, positives) and close(value["recall"], tp / positives)
        is_exact(value, confidence)


def test_groups_in_every_store(tmp_path):
    data = dataset(400, seed=14)
    for evaluator in stores(data, tmp_path).values():
        compare(evaluator.compute_group_recall("target", 0.55, "sender"), counted(data, 0.55, "sender"), 0.95, group_by="sender", score_threshold=0.55)
        compare(evaluator.compute_group_recall("target", 0.0, "size", confidence=0.8, datums=pc.field("region") == "north"),
                counted([c for c in data if c.metadata["region"] == "north"], 0.0, "size"), 0.8, group_by="size", score_threshold=0.0)


def test_small_large_and_absent_groups():
    items = [("one", 1, 1), ("two", 0, 2), ("all", 60, 60), ("none", 0, 40), ("big", 2900, 4000), ("rare", 3, 3000), (None, 4, 9)]
    data, i = [], 0
    for group, hits, total in items:
        for j in range(total):
            data.append(Classification(uid=f"m{i}", groundtruth="target", predictions=["target"], scores=[0.9 if j < hits else 0.1], metadata={"team": group} if group else None))
            i += 1
    data += [Classification(uid=f"n{j}", groundtruth="plain", predictions=["target"], scores=[0.7], metadata={"team": "quiet"}) for j in range(5)]
    evaluator = build(data, fields=[("team", "string")])
    compare(evaluator.compute_group_recall("target", 0.5, "team"), counted([c for c in data if c.metadata], 0.5, "team"), 0.95)
