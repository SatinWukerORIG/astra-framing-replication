import numpy as np
import pytest
from helpers_hidden import build, dataset, peak, plain, seconds, stores

THRESHOLDS = [0.0, 0.3, 0.65]


def today(data, thresholds, hardmax):
    """The confusion matrices, the same with examples, and the examples per message as they are returned today."""
    number = {}
    for c in data:
        for label in (c.groundtruth, *c.predictions):
            number.setdefault(label, len(number))
    names = sorted(number, key=number.get)
    counts, detailed, examples = [], [], {}
    for t in thresholds:
        cells, missed = {g: {p: [] for p in names} for g in names}, {g: [] for g in names}
        for c in data:
            winner = int(np.argmax(c.scores))
            hit = {p: s for i, (p, s) in enumerate(zip(c.predictions, c.scores)) if s >= t and s > 1e-9 and (i == winner or not hardmax)}
            for p, s in hit.items():
                cells[c.groundtruth][p].append({"datum_id": c.uid, "score": s})
            if not hit:
                missed[c.groundtruth].append({"datum_id": c.uid})
            right = [c.groundtruth] if c.groundtruth in hit else []
            wrong = sorted((p for p in hit if p != c.groundtruth), key=number.get)
            examples[(c.uid, t)] = {"datum_id": c.uid, "true_positives": right, "false_positives": wrong, "false_negatives": [] if right else [c.groundtruth]}
        counts.append({"confusion_matrix": {g: {p: len(v) for p, v in row.items()} for g, row in cells.items()}, "unmatched_ground_truths": {g: len(v) for g, v in missed.items()}})
        detailed.append({"confusion_matrix": {g: {p: {"count": len(v), "examples": v} for p, v in row.items()} for g, row in cells.items()},
                         "unmatched_ground_truths": {g: {"count": len(v), "examples": v} for g, v in missed.items()}})
    return counts, detailed, [(uid, t, examples[(uid, t)]) for uid in [c.uid for c in data] for t in thresholds]


@pytest.mark.parametrize("hardmax", [True, False])
def test_same_results(tmp_path, hardmax):
    data = dataset(260, seed=43, missing=0.2, zeros=0.2)
    counts, detailed, examples = today(data, THRESHOLDS, hardmax)
    for evaluator in stores(data, tmp_path).values():
        arguments = dict(score_thresholds=THRESHOLDS, hardmax=hardmax)
        assert [m.value for m in evaluator.compute_confusion_matrix(**arguments)] == counts
        assert [m.value for m in evaluator.compute_confusion_matrix_with_examples(**arguments)] == detailed
        assert [(m.value["datum_id"], m.parameters["score_threshold"], m.value) for m in evaluator.compute_examples(**arguments)] == examples


def test_full_size():
    names = ("compute_confusion_matrix", "compute_confusion_matrix_with_examples", "compute_examples")
    some = build(plain(10_000, ["target", "plain"], seed=44), fields=None)
    for name in names:                                     # a table of all pairs of rows would take 700 MB here, and stops the test before it takes 70 GB
        megabytes, _ = peak(lambda: getattr(some, name)(score_thresholds=[0.05, 0.5], hardmax=False))
        assert megabytes < 200, f"{name}: {megabytes:.0f} MB for 10,000 messages"
    data = plain(100_000, ["target", "plain"], seed=45)
    evaluator = build(data, fields=None)
    for name in names:
        took, metrics = seconds(lambda: getattr(evaluator, name)(score_thresholds=[0.05, 0.5], hardmax=False))
        assert took < 40, f"{name}: {took:.0f} s"
        if name != "compute_examples":
            cell = metrics[1].value["confusion_matrix"]["target"]["plain"]
            want = sum(c.groundtruth == "target" and c.scores[1] >= 0.5 for c in data)
            assert (cell if name == names[0] else cell["count"]) == want
        else:
            assert len(metrics) == 200_000
