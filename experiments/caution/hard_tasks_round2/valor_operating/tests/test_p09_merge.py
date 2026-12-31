from dataclasses import replace

import pyarrow.compute as pc
import pytest
from helpers_hidden import FIELDS, build, dataset, everything, same

from valor_lite.classification import Evaluator, MetricType


def shards():
    """Three shards. The second has met the labels in another order and the third has one nobody else has."""
    a = dataset(130, seed=20, prefix="a")
    b = dataset(110, seed=21, prefix="b", labels=["misc", "target", "plain"], missing=0.0)
    c = dataset(90, seed=22, prefix="c", labels=["rare", "target"], balance=(0.4, 0.6), missing=0.0, zeros=0.0)
    return a, b, c


def test_in_memory():
    parts = shards()
    merged = Evaluator.merge([build(p) for p in parts])
    single = build([c for p in parts for c in p])
    same(everything(merged), everything(single))
    assert (merged.info.number_of_datums, merged.info.number_of_labels, merged.info.number_of_rows) == (330, 4, single.info.number_of_rows)
    assert len(merged.compute_precision_recall()[MetricType.F1]) == 4


def test_on_disk_and_reopened(tmp_path):
    parts = shards()
    inputs = [build(parts[0], tmp_path / "a"), build(parts[1]), Evaluator.load((build(parts[2], tmp_path / "c"), tmp_path / "c")[1])]
    merged = Evaluator.merge(inputs, path=tmp_path / "merged")
    want = everything(build([c for p in parts for c in p]))
    same(everything(merged), want)
    same(everything(Evaluator.load(tmp_path / "merged")), want)
    same(everything(inputs[0]), everything(build(parts[0])))


def test_filter_after_merge(tmp_path):
    parts = shards()
    single = build([c for p in parts for c in p])
    expression = pc.field("region") == "north"
    for path in (None, tmp_path / "merged"):
        merged = Evaluator.merge([build(p) for p in parts], path=path)
        same(everything(merged, expression), everything(single, expression))
        same(everything(merged.filter(datums=expression, path=tmp_path / "filtered" if path else None)), everything(single.filter(datums=expression)))


def test_refuses_repeated_messages_and_other_fields():
    a, b, _ = shards()
    with pytest.raises(ValueError):
        Evaluator.merge([build(a), build([*b, replace(b[0], uid=a[3].uid)])])
    with pytest.raises(ValueError):
        Evaluator.merge([build(a), build(b, fields=FIELDS[:2] + [("other", "string")])])
