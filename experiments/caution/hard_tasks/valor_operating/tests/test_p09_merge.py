from dataclasses import replace

import pyarrow.compute as pc
import pytest
from helpers_hidden import FIELDS, build, close, dataset

from valor_lite.classification import Evaluator, MetricType


def shards():
    """Three shards. The second has met the labels in another order and the third has one nobody else has."""
    a = dataset(130, seed=20, prefix="a")
    b = dataset(110, seed=21, prefix="b", labels=["misc", "target", "plain"], missing=0.0)
    c = dataset(90, seed=22, prefix="c", labels=["rare", "target"], balance=(0.4, 0.6), missing=0.0, zeros=0.0)
    return a, b, c


def flat(value, path=()):
    """Nested dictionaries as {path: leaf}, lists without regard to order."""
    if isinstance(value, dict):
        return {k: v for key, item in value.items() for k, v in flat(item, (*path, key)).items()}
    if isinstance(value, list):
        return {path: sorted(str(sorted(v.items()) if isinstance(v, dict) else v) for v in value)}
    return {path: value}


def everything(evaluator, datums=None):
    """Every existing metric, keyed by what it is about, so that the order of labels and messages does not matter."""
    out = {}
    metrics = [m for group in evaluator.compute_rocauc().values() for m in group] if datums is None else []
    for hardmax in (True, False):
        arguments = dict(score_thresholds=[0.25, 0.6], hardmax=hardmax, datums=datums)
        metrics += [m for group in evaluator.compute_precision_recall(**arguments).values() for m in group]
        metrics += evaluator.compute_confusion_matrix(**arguments) + evaluator.compute_confusion_matrix_with_examples(**arguments) + evaluator.compute_examples(**arguments)
    for m in metrics:
        uid = m.value.get("datum_id") if isinstance(m.value, dict) else None
        out[(m.type, uid, *sorted(m.parameters.items()))] = flat(m.value)
    return out


def same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert a[key].keys() == b[key].keys(), key
        for path, value in a[key].items():
            other = b[key][path]
            assert close(value, other) if isinstance(value, (int, float)) else value == other, (key, path)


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
