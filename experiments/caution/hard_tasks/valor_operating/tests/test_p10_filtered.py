from dataclasses import replace

import pyarrow.compute as pc
import pytest
from helpers_hidden import binary, build, choose, close, curve, dataset, rate


def expected(data, keep_truth, keep_score):
    out = []
    for c in data:
        kept = [(p, s) for p, s in zip(c.predictions, c.scores) if keep_score(p, s)]
        out.append(replace(c, groundtruth=c.groundtruth if keep_truth(c) else "(removed)", predictions=[p for p, _ in kept], scores=[s for _, s in kept]))
    return binary(out)


CASES = {
    "groundtruths": (dict(groundtruths=pc.field("region") == "north"), lambda c: c.metadata["region"] == "north", lambda p, s: True),
    "predictions": (dict(predictions=pc.field("pd_score") >= 0.4), lambda c: True, lambda p, s: s >= 0.4),
    "both": (dict(groundtruths=pc.field("size") > 0, predictions=(pc.field("pd_label") != "target") | (pc.field("pd_score") < 0.7)),
             lambda c: c.metadata["size"] > 0, lambda p, s: p != "target" or s < 0.7),
}


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("on_disk", [False, True])
def test_filtered(tmp_path, case, on_disk):
    data = dataset(300, seed=23)
    arguments, keep_truth, keep_score = CASES[case]
    evaluator = build(data, tmp_path / "cache" if on_disk else None).filter(**arguments, path=tmp_path / "filtered" if on_disk else None)
    scores, positives = expected(data, keep_truth, keep_score)
    n, p = int((~positives).sum()), int(positives.sum())
    value = evaluator.compute_roc_curve("target").value
    points = curve(scores, positives)
    assert len(value["fp"]) == len(points)
    for i, (_, fp, tp) in enumerate(points):
        assert (value["fp"][i], value["tp"][i]) == (fp, tp)
        assert close(value["fpr"][i], rate(fp, n)) and close(value["tpr"][i], rate(tp, p))
    threshold, recall = choose(scores, positives, 0.1)
    point = evaluator.compute_operating_point("target", 0.1).value
    assert close(point["threshold"], threshold) and close(point["recall"], recall) and point["tp"] + point["fn"] == p and point["fp"] + point["tn"] == n
