import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, checked, close, curve, dataset, rate, stores


def compare(value, scores, positives):
    points, p, n = curve(scores, positives), int(positives.sum()), int((~positives).sum())
    assert len(value["thresholds"]) == len(value["fp"]) == len(value["tp"]) == len(value["fpr"]) == len(value["tpr"]) == len(points)
    assert value["thresholds"][0] is None
    for i, (threshold, fp, tp) in enumerate(points):
        assert i == 0 or close(value["thresholds"][i], threshold)
        assert (value["fp"][i], value["tp"][i]) == (fp, tp), i
        assert close(value["fpr"][i], rate(fp, n)) and close(value["tpr"][i], rate(tp, p)), i


@pytest.mark.parametrize("label", ["target", "misc"])
def test_every_point(tmp_path, label):
    data = dataset(400, seed=4)
    for evaluator in stores(data, tmp_path).values():
        compare(checked(evaluator.compute_roc_curve(label), "ROCCurve", label=label), *binary(data, label))


def test_subset_without_zero_scores(tmp_path):
    data = dataset(400, seed=5, zeros=0.0, missing=0.0)
    subset = [c for c in data if c.metadata["split"] == "tune"]
    for evaluator in stores(data, tmp_path).values():
        value = evaluator.compute_roc_curve("target", datums=pc.field("split") == "tune").value
        compare(value, *binary(subset))
        assert value["thresholds"][-1] > 0 and value["fpr"][-1] == value["tpr"][-1] == 1.0


def test_no_positives_and_unknown_label():
    data = [c for c in dataset(80, seed=6) if c.groundtruth != "target"]
    evaluator = build(data)
    compare(evaluator.compute_roc_curve("target").value, *binary(data))
    with pytest.raises(ValueError):
        evaluator.compute_roc_curve("nowhere")
