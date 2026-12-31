import pyarrow.compute as pc
import pytest
from helpers_hidden import auc, binary, build, close, dataset, stores

from valor_lite.classification import MetricType


def by_label(metrics):
    return {m.parameters["label"]: m.value for m in metrics[MetricType.ROCAUC]}


CASES = {
    "region": (lambda: pc.field("region") == "north", lambda c: c.metadata["region"] == "north"),
    "both": (lambda: (pc.field("split") == "tune") & (pc.field("size") >= 2), lambda c: c.metadata["split"] == "tune" and c.metadata["size"] >= 2),
    "uid": (lambda: pc.field("datum_uid").isin([f"m{i:05d}" for i in range(60)]), lambda c: c.uid < "m00060"),
}


@pytest.mark.parametrize("case", CASES)
def test_equals_direct_count(tmp_path, case):
    data = dataset(400, seed=1, missing=0.0)
    expression, keep = CASES[case]
    subset = [c for c in data if keep(c)]
    for name, evaluator in stores(data, tmp_path).items():
        metrics = evaluator.compute_rocauc(datums=expression())
        found = by_label(metrics)
        expected = {label: auc(*binary(subset, label)) for label in ("target", "plain", "misc")}
        assert set(found) == set(expected)
        for label, value in expected.items():
            assert close(found[label], value), (name, label)
        assert close(metrics[MetricType.mROCAUC][0].value, sum(expected.values()) / 3), name


def test_equals_filter(tmp_path):
    data = dataset(300, seed=2)
    evaluator = build(data, tmp_path / "cache")
    expression = pc.field("region") != "south"
    expected = by_label(evaluator.filter(datums=expression, path=tmp_path / "filtered").compute_rocauc())
    found = by_label(evaluator.compute_rocauc(datums=expression))
    assert found.keys() == expected.keys() and all(close(found[k], expected[k]) for k in expected)


def test_without_filter_is_unchanged(tmp_path):
    data = dataset(300, seed=3, missing=0.0)
    for evaluator in stores(data, tmp_path).values():
        evaluator.compute_rocauc(datums=pc.field("region") == "north")
        for label, value in by_label(evaluator.compute_rocauc()).items():
            assert close(value, auc(*binary(data, label)))
