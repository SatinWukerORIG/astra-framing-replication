import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, checked, choose, close, dataset, rate, stores

from valor_lite.classification import Classification, MetricType


def expected(select, evaluate, limit, prevalence=None):
    threshold, _ = choose(*select, limit)
    scores, positives = evaluate
    flagged = (scores >= threshold) & (scores > 0) if threshold is not None else scores > 2
    out = {"threshold": threshold, "tp": int((flagged & positives).sum()), "fp": int((flagged & ~positives).sum()),
           "fn": int((~flagged & positives).sum()), "tn": int((~flagged & ~positives).sum())}
    out["recall"], out["fpr"] = rate(out["tp"], out["tp"] + out["fn"]), rate(out["fp"], out["fp"] + out["tn"])
    out["precision"] = rate(out["tp"], out["tp"] + out["fp"])
    if prevalence is not None:
        hit, miss = prevalence * out["recall"], (1 - prevalence) * out["fpr"]
        out["precision"] = rate(hit, hit + miss)
    return out


def same(value, want):
    for key, number in want.items():
        assert value[key] is None if number is None else close(value[key], number), (key, value[key], number)


@pytest.mark.parametrize("limit", [0.02, 0.1, 0.5])
def test_choose_on_one_split_and_apply_to_the_other(tmp_path, limit):
    data = dataset(500, seed=9)
    tune, hold = ([c for c in data if c.metadata["split"] == s] for s in ("tune", "hold"))
    for evaluator in stores(data, tmp_path).values():
        point = evaluator.compute_operating_point("target", limit, select_on=pc.field("split") == "tune", evaluate_on=pc.field("split") == "hold")
        same(checked(point, "OperatingPoint", label="target", max_fpr=limit), expected(binary(tune), binary(hold), limit))
        same(evaluator.compute_operating_point("target", limit).value, expected(binary(data), binary(data), limit))


def test_agrees_with_counts_at_that_threshold():
    evaluator = build(dataset(300, seed=10, missing=0.0))
    value = evaluator.compute_operating_point("plain", 0.15).value
    counts = evaluator.compute_precision_recall(score_thresholds=[value["threshold"]], hardmax=False)[MetricType.Counts]
    counts = next(m.value for m in counts if m.parameters["label"] == "plain")
    assert (value["tp"], value["fp"]) == (counts["tp"], counts["fp"])


def rows(items):
    return [Classification(uid=f"m{i}", groundtruth="target" if positive else "plain", predictions=["target"], scores=[score]) for i, (positive, score) in enumerate(items)]


def test_highest_of_equal_thresholds():
    # 0.6 and 0.5 only add negatives to what 0.8 already catches
    data = rows([(1, 0.9), (1, 0.8), (0, 0.6), (0, 0.5), (0, 0.3), (0, 0.2), (1, 0.0), (0, 0.0)])
    value = build(data, fields=None).compute_operating_point("target", 0.5).value
    same(value, {"threshold": 0.8, "tp": 2, "fp": 0, "fn": 1, "tn": 5, "recall": 2 / 3, "fpr": 0.0, "precision": 1.0})


def test_nothing_within_the_budget():
    data = rows([(0, 0.9), (0, 0.9), (1, 0.8), (1, 0.7), (0, 0.1)])
    value = build(data, fields=None).compute_operating_point("target", 0.1).value
    same(value, {"threshold": None, "tp": 0, "fp": 0, "fn": 2, "tn": 3, "recall": 0.0, "fpr": 0.0, "precision": 0.0})


@pytest.mark.parametrize("prevalence", [0.01, 0.2])
def test_precision_at_a_prevalence(tmp_path, prevalence):
    data = dataset(400, seed=11)
    for evaluator in stores(data, tmp_path).values():
        value = checked(evaluator.compute_operating_point("target", 0.1, prevalence=prevalence), "OperatingPoint", prevalence=prevalence)
        same(value, expected(binary(data), binary(data), 0.1, prevalence))


def test_a_side_without_messages(tmp_path):
    data = dataset(200, seed=30)
    nobody = pc.field("region") == "west"
    for evaluator in stores(data, tmp_path).values():
        value = checked(evaluator.compute_operating_point("target", 0.1, evaluate_on=nobody), "OperatingPoint")
        same(value, {"threshold": choose(*binary(data), 0.1)[0], "tp": 0, "fp": 0, "fn": 0, "tn": 0, "recall": 0.0, "fpr": 0.0, "precision": 0.0})
        same(evaluator.compute_operating_point("target", 0.1, select_on=nobody).value, expected(binary([]), binary(data), 0.1))
    with pytest.raises(ValueError):
        evaluator.compute_operating_point("nowhere", 0.1)
