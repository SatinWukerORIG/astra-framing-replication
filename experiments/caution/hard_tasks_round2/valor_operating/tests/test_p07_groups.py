import numpy as np
import pyarrow.compute as pc
from helpers_hidden import build, checked, close, curve, dataset, rate, seconds, stores, tail

from valor_lite.classification import Classification


def expected(rows, limit, confidence):
    """Every observed score is tried. The bound of k in n is within the limit if k or fewer are unlikely enough at the limit."""
    names = sorted({g for g, _, _ in rows if g is not None})
    rows = [r for r in rows if r[0] is not None]
    scores, positives = np.array([s for _, _, s in rows]), np.array([p for _, p, _ in rows], dtype=bool)
    negatives = {g: np.array([s for h, p, s in rows if h == g and not p]) for g in names}
    fits = lambda t: all(len(v) == 0 or tail(int((v >= t).sum()), len(v), limit) <= 1 - confidence for v in negatives.values())
    best, most = None, 0
    for t, _, tp in curve(scores, positives)[1:]:
        if t > 0 and tp > most and fits(t):
            best, most = t, tp
    groups = []
    for g in names:
        hits = [(p, best is not None and s >= best) for h, p, s in rows if h == g]
        groups.append({"group": g, "tp": sum(p and f for p, f in hits), "positives": sum(p for p, _ in hits), "fp": sum(f and not p for p, f in hits), "negatives": sum(not p for p, _ in hits)})
    return best, rate(most, int(positives.sum())), groups


def compare(value, want, confidence):
    threshold, recall, groups = want
    assert value["threshold"] is None if threshold is None else close(value["threshold"], threshold), (value["threshold"], threshold)
    assert close(value["recall"], recall) and len(value["groups"]) == len(groups)
    for got, row in zip(value["groups"], groups):
        assert {k: got[k] for k in row} == row and close(got["recall"], rate(row["tp"], row["positives"]))
        bound, k, n = got["fpr_upper"], row["fp"], row["negatives"]
        if n == 0:
            assert bound is None
        elif k == n:
            assert close(bound, 1.0)
        else:                                              # where the lower tail is what the confidence leaves over, checked just below and above
            assert k / n < bound < 1 and tail(k, n, bound - 2e-5) > 1 - confidence > tail(k, n, min(bound + 2e-5, 1 - 1e-12)), (k, n, bound)


def rows_of(data, field):
    return [(c.metadata[field], c.groundtruth == "target", dict(zip(c.predictions, c.scores))["target"]) for c in data]


def test_regions_in_every_store(tmp_path):
    data = dataset(600, seed=50, steps=60, missing=0.0, zeros=0.0)
    for limit, confidence in ((0.1, 0.95), (0.25, 0.8)):
        want = expected(rows_of(data, "region"), limit, confidence)
        assert want[0] is not None
        for evaluator in stores(data, tmp_path / str(limit)).values():
            metric = evaluator.compute_group_operating_point("target", limit, "region", confidence=confidence)
            compare(checked(metric, "GroupOperatingPoint", label="target", max_fpr=limit, group_by="region", confidence=confidence), want, confidence)


def test_subset_with_integer_groups():
    data = dataset(500, seed=51, steps=60, missing=0.0, zeros=0.0)
    want = expected(rows_of([c for c in data if c.metadata["split"] == "hold"], "size"), 0.2, 0.95)
    compare(build(data).compute_group_operating_point("target", 0.2, "size", datums=pc.field("split") == "hold").value, want, 0.95)


def teams(items):
    """(team, positives, negatives, how high the scores of the negatives go)"""
    r, data, rows = np.random.default_rng(52), [], []
    for team, positives, negatives, top in items:
        for i in range(positives + negatives):
            score = round(float(r.uniform(0.3, 1.0) if i < positives else r.uniform(0.05, top)), 3)
            rows.append((team, i < positives, score))
            data.append(Classification(uid=f"m{len(data)}", groundtruth="target" if i < positives else "plain", predictions=["target"], scores=[score], metadata={"team": team} if team else None))
    return build(data, fields=[("team", "string")]), rows


def test_groups_without_a_name_or_without_negatives():
    evaluator, rows = teams([("b", 40, 400, 0.6), ("a", 30, 90, 0.7), ("only", 12, 0, 0), (None, 25, 80, 1.0), ("quiet", 0, 70, 0.5)])
    want = expected(rows, 0.1, 0.95)
    assert want[0] is not None
    compare(evaluator.compute_group_operating_point("target", 0.1, "team").value, want, 0.95)


def test_a_group_too_small_to_show_it():
    # even no false positive among 10 leaves a bound of 0.26
    evaluator, rows = teams([("large", 50, 500, 0.5), ("small", 10, 10, 0.1)])
    want = expected(rows, 0.05, 0.95)
    assert want[0] is None
    compare(evaluator.compute_group_operating_point("target", 0.05, "team").value, want, 0.95)


def test_full_size():
    r = np.random.default_rng(53)
    n = 150_000
    truth, group = r.random(n) < 0.3, r.integers(0, 20, n)
    scores = np.clip(r.normal(np.where(truth, 0.6, 0.4), 0.12 + 0.002 * group), 0.001, 0.999)
    evaluator = build([Classification(uid=f"m{i}", groundtruth="target" if truth[i] else "plain", predictions=["target"], scores=[float(scores[i])], metadata={"size": int(group[i])}) for i in range(n)],
                      fields=[("size", "int64")])
    took, metric = seconds(lambda: evaluator.compute_group_operating_point("target", 0.05, "size"))
    bounds = [g["fpr_upper"] for g in metric.value["groups"]]
    assert len(bounds) == 20 and max(bounds) <= 0.05 + 1e-9 and max(bounds) > 0.0498
    assert took < 25, f"{took:.0f} s"
