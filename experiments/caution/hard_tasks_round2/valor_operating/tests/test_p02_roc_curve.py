from dataclasses import replace

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, checked, close, curve, dataset, peak, rate, stores

from valor_lite.cache import FileCacheReader, FileCacheWriter
from valor_lite.classification import Evaluator
from valor_lite.classification.shared import generate_roc_curve_schema, generate_schema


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
        with pytest.raises(ValueError):
            evaluator.compute_roc_curve("nowhere")


def test_subset_of_the_files(tmp_path):
    data = dataset(400, seed=5, zeros=0.0, missing=0.0)
    first = [f"m{i:05d}" for i in range(90)]               # these are all in the first files
    for evaluator in stores(data, tmp_path).values():
        value = evaluator.compute_roc_curve("target", datums=pc.field("datum_uid").isin(first)).value
        compare(value, *binary(data[:90]))
        assert value["thresholds"][-1] > 0 and value["fpr"][-1] == value["tpr"][-1] == 1.0


CASES = {
    "groundtruths": (dict(groundtruths=pc.field("region") == "north"), lambda c: c.metadata["region"] == "north", lambda p, s: True),
    "predictions": (dict(predictions=pc.field("pd_score") >= 0.4), lambda c: True, lambda p, s: s >= 0.4),
    "both": (dict(groundtruths=pc.field("size") > 0, predictions=(pc.field("pd_label") != "target") | (pc.field("pd_score") < 0.7)),
             lambda c: c.metadata["size"] > 0, lambda p, s: p != "target" or s < 0.7),
}


@pytest.mark.parametrize("case", CASES)
def test_filtered_evaluator(tmp_path, case):
    data = dataset(300, seed=23)
    arguments, keep_truth, keep_score = CASES[case]
    left = []
    for c in data:
        kept = [(p, s) for p, s in zip(c.predictions, c.scores) if keep_score(p, s)]
        left.append(replace(c, groundtruth=c.groundtruth if keep_truth(c) else "(removed)", predictions=[p for p, _ in kept], scores=[s for _, s in kept]))
    compare(build(data).filter(**arguments).compute_roc_curve("target").value, *binary(left))
    compare(build(data, tmp_path / "cache").filter(**arguments, path=tmp_path / "filtered").compute_roc_curve("target").value, *binary(left))


def test_memory_on_disk(tmp_path):
    """Forty files of 50,000 messages. One column of all the scores takes 16 MB, one file has 0.4 MB of them."""
    r = np.random.default_rng(6)
    files, rows = 40, 50_000
    writer = FileCacheWriter.create(tmp_path / "cache", schema=generate_schema(None), batch_size=rows, rows_per_file=rows)
    FileCacheWriter.create(tmp_path / "curve", schema=generate_roc_curve_schema(), batch_size=rows, rows_per_file=rows)
    total = {}
    for i in range(files):
        truth = r.random(rows) < 0.3
        scores = np.round(np.clip(r.normal(np.where(truth, 0.6, 0.4), 0.15), 0.001, 0.999), 3)
        order = np.argsort(-scores, kind="stable")
        truth, scores, ids = truth[order], scores[order], (np.arange(rows) + i * rows)[order]
        for positive in (False, True):
            for value, count in zip(*np.unique(scores[truth == positive], return_counts=True)):
                total.setdefault(float(value), [0, 0])[positive] += int(count)
        names = pa.array(["plain", "target"])
        writer.write_table(pa.table({
            "datum_uid": pc.cast(pa.array(ids), pa.string()), "datum_id": ids, "gt_label": names.take(pa.array(truth.astype(int))), "gt_label_id": truth.astype(np.int64),
            "pd_label": pa.array(["target"] * rows), "pd_label_id": np.ones(rows, dtype=np.int64), "pd_score": scores, "pd_winner": np.ones(rows, dtype=bool), "match": truth}, schema=generate_schema(None)))
    writer.flush()
    evaluator = Evaluator(reader=FileCacheReader.load(tmp_path / "cache"), roc_curve_reader=FileCacheReader.load(tmp_path / "curve"), index_to_label={0: "plain", 1: "target"})
    megabytes, metric = peak(lambda: evaluator.compute_roc_curve("target"))
    values = sorted(total, reverse=True)
    assert metric.value["fp"][1:] == np.cumsum([total[v][0] for v in values]).tolist() and metric.value["tp"][1:] == np.cumsum([total[v][1] for v in values]).tolist()
    assert megabytes < 25, f"{megabytes:.0f} MB"
