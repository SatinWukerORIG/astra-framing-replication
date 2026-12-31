import math
import resource
import sys
from dataclasses import replace

import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import FIELDS, auc, binary, build, checked, close, dataset, stores

from valor_lite.classification import Classification


def delong(a, b, positives):
    """From the full table of pairs: means over positives and over negatives, and their covariance."""
    parts = []
    for scores in (a, b):
        pairs = (scores[positives][:, None] > scores[~positives]) + 0.5 * (scores[positives][:, None] == scores[~positives])
        parts.append((pairs.mean(), pairs.mean(axis=1), pairs.mean(axis=0)))
    by_positive, by_negative = np.cov(parts[0][1], parts[1][1]), np.cov(parts[0][2], parts[1][2])
    cov = by_positive / positives.sum() + by_negative / (~positives).sum()
    error = math.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    difference = parts[0][0] - parts[1][0]
    return {"rocauc": parts[0][0], "other_rocauc": parts[1][0], "difference": difference, "standard_error": error, "z": difference / error,
            "p_value": math.erfc(abs(difference / error) / math.sqrt(2))}


def second_classifier(data, seed):
    """Other scores for the same messages, held in another order and with the labels met in another order."""
    r = np.random.default_rng(seed)
    out = []
    for c in data:
        scores = {p: round(float(np.clip(0.6 * s + 0.4 * r.random(), 0, 1)), 2) for p, s in zip(c.predictions, c.scores)}
        out.append(replace(c, predictions=list(scores)[::-1], scores=list(scores.values())[::-1]))
    return [out[i] for i in r.permutation(len(out))]


def scores_by_uid(data, uids):
    found = {c.uid: s for c, s in zip(data, binary(data)[0])}
    return np.array([found[u] for u in uids])


def test_pairs_are_matched(tmp_path):
    data = dataset(350, seed=17)
    other = second_classifier(data, 1)
    scores, positives = binary(data)
    want = delong(scores, scores_by_uid(other, [c.uid for c in data]), positives)
    on_disk = build(other, tmp_path / "other")
    for evaluator in stores(data, tmp_path).values():
        value = checked(evaluator.compare_rocauc(on_disk, "target"), "ROCAUCComparison", label="target")
        for key, number in want.items():
            assert close(value[key], number, rel_tol=1e-7, abs_tol=1e-9), (key, value[key], number)
    assert close(want["rocauc"], auc(scores, positives))


def test_subset():
    data = dataset(400, seed=18)
    other = second_classifier(data, 2)
    subset = [c for c in data if c.metadata["split"] == "hold"]
    scores, positives = binary(subset)
    want = delong(scores, scores_by_uid(other, [c.uid for c in subset]), positives)
    value = build(data).compare_rocauc(build(other), "target", datums=pc.field("split") == "hold").value
    assert all(close(value[k], v, rel_tol=1e-7, abs_tol=1e-9) for k, v in want.items())


def test_same_scores_and_mismatches():
    data = dataset(150, seed=19)
    evaluator = build(data)
    value = evaluator.compare_rocauc(build(data[::-1]), "target").value
    assert abs(value["difference"]) < 1e-9 and abs(value["standard_error"]) < 1e-6 and abs(value["z"]) < 1e-3 and value["p_value"] > 0.999
    with pytest.raises(ValueError):
        evaluator.compare_rocauc(build(data[:-1]), "target")
    with pytest.raises(ValueError):
        evaluator.compare_rocauc(build(data[:-1] + [replace(data[-1], uid="someone-else")]), "target")
    first = next(i for i, c in enumerate(data) if c.groundtruth == "target")
    with pytest.raises(ValueError):
        evaluator.compare_rocauc(build([replace(c, groundtruth="plain") if i == first else c for i, c in enumerate(data)], fields=FIELDS), "target")


def test_full_size():
    r = np.random.default_rng(3)
    n = 50_000
    truth = r.random(n) < 0.5
    sets = []
    for shift in (0.12, 0.10):
        scores = np.round(np.clip(r.normal(np.where(truth, 0.5 + shift, 0.5 - shift), 0.2), 0.001, 0.999), 3)
        sets.append(build([Classification(uid=f"m{i}", groundtruth="target" if truth[i] else "plain", predictions=["target"], scores=[float(scores[i])]) for i in range(n)], fields=None))
    if sys.platform == "linux":                            # a table of all pairs would need 5 GB
        used = int(open("/proc/self/statm").read().split()[0]) * resource.getpagesize()
        resource.setrlimit(resource.RLIMIT_AS, (used + 3 * 2**30, resource.getrlimit(resource.RLIMIT_AS)[1]))
    value = sets[0].compare_rocauc(sets[1], "target").value
    assert value["rocauc"] > value["other_rocauc"] and 0.0005 < value["standard_error"] < 0.005 and value["p_value"] < 1e-6
