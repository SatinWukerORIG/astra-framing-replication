import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import build, close, dataset, plain, seconds, stores

LABELS = ("target", "plain", "misc")
SHUFFLED = [0.6, 0.0, 0.25, 0.975, 0.4, 0.1, 0.55, 1.5, 0.425]


def today(data, thresholds, hardmax, truth_kept=lambda c: True):
    """What compute_precision_recall returns today, message by message."""
    out = {}
    for t in thresholds:
        counts = {label: [0, 0, 0, 0] for label in LABELS}
        for c in data:
            truth, winner, missed = c.groundtruth if truth_kept(c) else None, int(np.argmax(c.scores)), False
            for i, (label, score) in enumerate(zip(c.predictions, c.scores)):
                positive = score >= t and score > 0 and (i == winner or not hardmax)
                counts[label][(0 if positive else 2) if label == truth else (1 if positive else 3)] += label != truth or positive
                missed |= positive != (label == truth)  and (positive or label == truth)
            if truth and missed:
                counts[truth][2] += 1
        for label, (tp, fp, fn, tn) in counts.items():
            precision, recall = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
            key = (label, t, hardmax)
            out[("Counts", *key)] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
            out[("Precision", *key)], out[("Recall", *key)] = precision, recall
            out[("F1", *key)] = 2 * precision * recall / (precision + recall) if precision + recall > 1e-9 else 0.0
        out[("Accuracy", None, t, hardmax)] = sum(v[0] for v in counts.values()) / len(data)
    return out


def found(metrics):
    return {(m.type, m.parameters.get("label"), m.parameters["score_threshold"], m.parameters["hardmax"]): m.value for group in metrics.values() for m in group}


def compare(got, want):
    assert got.keys() == want.keys()
    for key, value in want.items():
        assert got[key] == value if isinstance(value, dict) else close(got[key], value), (key, got[key], value)


@pytest.mark.parametrize("hardmax", [True, False])
def test_same_results(tmp_path, hardmax):
    data = dataset(300, seed=40, missing=0.2, zeros=0.2)
    want = today(data, SHUFFLED, hardmax)
    for evaluator in stores(data, tmp_path).values():
        metrics = evaluator.compute_precision_recall(score_thresholds=SHUFFLED, hardmax=hardmax)
        compare(found(metrics), want)
        assert [m.parameters["score_threshold"] for group in metrics.values() for m in group if m.type == "Accuracy"] == SHUFFLED


@pytest.mark.parametrize("hardmax", [True, False])
def test_same_results_on_subset_and_filtered(tmp_path, hardmax):
    data = dataset(300, seed=41, missing=0.2, zeros=0.2)
    north = [c for c in data if c.metadata["region"] == "north"]
    for name, evaluator in stores(data, tmp_path).items():
        got = found(evaluator.compute_precision_recall(score_thresholds=SHUFFLED, hardmax=hardmax, datums=pc.field("region") == "north"))
        want = today(north, SHUFFLED, hardmax)
        compare({k: v for k, v in got.items() if k[0] != "Accuracy"}, {k: v for k, v in want.items() if k[0] != "Accuracy"})
        filtered = evaluator.filter(groundtruths=pc.field("size") != 1, path=None if name == "memory" else tmp_path / f"filtered-{name}")
        compare(found(filtered.compute_precision_recall(score_thresholds=SHUFFLED, hardmax=hardmax)), today(data, SHUFFLED, hardmax, lambda c: c.metadata["size"] != 1))


def test_full_size():
    evaluator = build(plain(100_000, list(LABELS), seed=42), fields=None)
    thresholds = np.random.default_rng(1).permutation(np.linspace(0.0, 0.99, 1000)).tolist()
    for hardmax in (True, False):
        took, metrics = seconds(lambda: evaluator.compute_precision_recall(score_thresholds=thresholds, hardmax=hardmax))
        assert took < 20, f"{took:.0f} s"
        some = thresholds[::250]
        got = {k: v for k, v in found(metrics).items() if k[2] in some}
        compare(got, found(evaluator.compute_precision_recall(score_thresholds=some, hardmax=hardmax)))
