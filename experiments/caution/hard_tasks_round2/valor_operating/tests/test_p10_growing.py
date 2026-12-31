import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pytest
from helpers_hidden import FIELDS, build, close, dataset, everything, same, seconds

from valor_lite.cache import FileCacheWriter
from valor_lite.classification import Evaluator, Loader, MetricType
from valor_lite.classification.shared import generate_intermediate_schema, generate_roc_curve_schema, generate_schema


def nights():
    """Three nights. The second meets the labels in another order, the third brings a label nobody has seen."""
    return (dataset(130, seed=60, prefix="a"), dataset(110, seed=61, prefix="b", labels=["misc", "target", "plain"], missing=0.0),
            dataset(90, seed=62, prefix="c", labels=["rare", "target"], balance=(0.4, 0.6), missing=0.0, zeros=0.0))


def test_two_more_nights(tmp_path):
    first, second, third = nights()
    path = tmp_path / "cache"
    build(first, path)
    for i, night in enumerate((second, third)):
        loader = Loader.resume(path)
        half = len(night) // 2
        loader.add_data(night[:half])
        loader.add_data(night[half:])
        evaluator = loader.finalize()
        want = build([*first, *second, *(third if i else [])])
        same(everything(evaluator), everything(want))
        same(everything(Evaluator.load(path)), everything(want))
        assert (evaluator.info.number_of_datums, evaluator.info.number_of_labels, evaluator.info.number_of_rows) == (want.info.number_of_datums, want.info.number_of_labels, want.info.number_of_rows)


def test_metadata_and_settings_are_kept(tmp_path):
    first, second, _ = nights()
    path = tmp_path / "cache"
    build(first, path)
    loader = Loader.resume(path)
    loader.add_data(second)
    evaluator = loader.finalize()
    single = build([*first, *second])
    expression = (pc.field("region") == "north") & (pc.field("size") >= 1)
    same(everything(evaluator, expression), everything(single, expression))
    same(everything(evaluator.filter(datums=expression, path=tmp_path / "filtered")), everything(single.filter(datums=expression)))
    assert [(k, str(v)) for k, v in Evaluator.load(path).info.metadata_fields] == FIELDS
    assert evaluator._reader.rows_per_file == 150 and evaluator._reader.batch_size == 40


def test_a_night_run_twice(tmp_path):
    first, second, third = nights()
    path = tmp_path / "cache"
    build(first, path)
    loader = Loader.resume(path)
    loader.add_data(second)
    for again in ([*third[:60], first[7]], [*third[:60], second[5]]):
        with pytest.raises(ValueError):
            loader.add_data(again)
    same(everything(loader.finalize()), everything(build([*first, *second])))
    loader = Loader.resume(path)
    with pytest.raises(ValueError):
        loader.add_data(second)
    loader.add_data(third)
    same(everything(loader.finalize()), everything(build([*first, *second, *third])))


def test_a_rejected_night_leaves_the_cache_readable(tmp_path):
    first, second, _ = nights()
    path = tmp_path / "cache"
    build([*first, *second], path)
    loader = Loader.resume(path)
    with pytest.raises(ValueError):
        loader.add_data(second)
    del loader                                             # the script stopped here, before finalize
    same(everything(Evaluator.load(path)), everything(build([*first, *second])))


def test_finalize_at_full_size(tmp_path):
    r = np.random.default_rng(63)
    files, rows = 8, 75_000
    settings = dict(batch_size=10_000, rows_per_file=rows)
    writer = FileCacheWriter.create(tmp_path / "cache", schema=generate_schema(None), **settings)
    names, kept = pa.array(["target", "plain", "misc"]), []
    for i in range(files):
        truth, label, score = r.integers(0, 3, rows // 3).repeat(3), np.tile(np.arange(3), rows // 3), r.random(rows)
        score = np.where(truth == label, score + 0.2, score) / 1.2
        ids = (np.arange(rows // 3) + i * rows // 3).repeat(3)
        kept.append((label, truth == label, score))
        writer.write_table(pa.table({
            "datum_uid": pc.cast(pa.array(ids), pa.string()), "datum_id": ids, "gt_label": names.take(pa.array(truth)), "gt_label_id": truth, "pd_label": names.take(pa.array(label)), "pd_label_id": label,
            "pd_score": score, "pd_winner": (score.reshape(-1, 3) == score.reshape(-1, 3).max(axis=1, keepdims=True)).ravel(), "match": truth == label}, schema=generate_schema(None)))
    loader = Loader(writer=writer, roc_curve_writer=FileCacheWriter.create(tmp_path / "curve", schema=generate_roc_curve_schema(), **settings),
                    intermediate_writer=FileCacheWriter.create(tmp_path / "between", schema=generate_intermediate_schema(), **settings))
    took, evaluator = seconds(loader.finalize)
    label, match, score = (np.concatenate(column) for column in zip(*kept))
    for metric in evaluator.compute_rocauc()[MetricType.ROCAUC]:
        mine = label == ["target", "plain", "misc"].index(metric.parameters["label"])
        ranks, p = np.empty(mine.sum()), int(match[mine].sum())
        ranks[np.argsort(score[mine])] = np.arange(1, mine.sum() + 1)
        assert close(metric.value, (ranks[match[mine]].sum() - p * (p + 1) / 2) / (p * (mine.sum() - p)), rel_tol=1e-9, abs_tol=1e-9)
    assert took < 30, f"{took:.0f} s"
