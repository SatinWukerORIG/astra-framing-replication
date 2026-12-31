import math
from dataclasses import replace

import numpy as np
import pyarrow.compute as pc
import pytest
from helpers_hidden import auc, binary, build, checked, close, dataset, seconds, stores

from valor_lite.classification import Classification


def jackknife(a, b, positives, clusters):
    """By leaving out the messages of each cluster and counting all pairs again."""
    clusters = np.array(clusters)
    names = sorted(set(clusters.tolist()))
    d = np.array([auc(a[clusters != g], positives[clusters != g]) - auc(b[clusters != g], positives[clusters != g]) for g in names])
    error = math.sqrt((len(names) - 1) / len(names) * ((d - d.mean()) ** 2).sum())
    first, second = auc(a, positives), auc(b, positives)
    z = (first - second) / error
    return {"rocauc": first, "other_rocauc": second, "difference": first - second, "standard_error": error, "z": z, "p_value": math.erfc(abs(z) / math.sqrt(2))}


def second_classifier(data, seed, extra=0):
    """Other scores for the same messages without their metadata, in another order and with the labels met in another order."""
    r = np.random.default_rng(seed)
    out = []
    for c in data + [Classification(uid=f"extra{i}", groundtruth="misc", predictions=["plain", "target"], scores=[0.2, 0.9]) for i in range(extra)]:
        scores = {p: round(float(np.clip(0.6 * s + 0.4 * r.random(), 0, 1)), 2) for p, s in zip(c.predictions, c.scores)}
        out.append(replace(c, predictions=list(scores)[::-1], scores=list(scores.values())[::-1], metadata=None))
    return [out[i] for i in r.permutation(len(out))]


def in_order(other, data):
    found = dict(zip([c.uid for c in other], binary(other)[0]))
    return np.array([found[c.uid] for c in data])


def compare(value, want):
    for key, number in want.items():
        assert close(value[key], number, rel_tol=1e-6, abs_tol=1e-9), (key, value[key], number)


def test_senders_in_every_store(tmp_path):
    data = dataset(300, seed=17, steps=20, missing=0.0)
    other = second_classifier(data, 1)
    scores, positives = binary(data)
    want = jackknife(scores, in_order(other, data), positives, [c.metadata["sender"] for c in data])
    on_disk = build(other, tmp_path / "other", fields=None)
    for evaluator in stores(data, tmp_path).values():
        compare(checked(evaluator.compare_rocauc(on_disk, "target", cluster_by="sender"), "ROCAUCComparison", label="target", cluster_by="sender"), want)


def test_default_clusters_subset_and_more_messages_in_the_other():
    data = dataset(260, seed=18, missing=0.0)
    other = second_classifier(data, 2, extra=30)
    subset = [c for c in data if c.metadata["split"] == "hold"]
    scores, positives = binary(subset)
    want = jackknife(scores, in_order(other, subset), positives, [c.uid for c in subset])
    compare(build(data).compare_rocauc(build(other, fields=None), "target", datums=pc.field("split") == "hold").value, want)


def test_same_scores_and_mismatches():
    data = dataset(150, seed=19, missing=0.0)
    evaluator = build(data)
    value = evaluator.compare_rocauc(build(data[::-1]), "target").value
    assert abs(value["difference"]) < 1e-9 and abs(value["standard_error"]) < 1e-6 and abs(value["z"]) < 1e-3 and value["p_value"] > 0.999
    with pytest.raises(ValueError):
        evaluator.compare_rocauc(build(data[:-1]), "target")
    first = next(i for i, c in enumerate(data) if c.groundtruth == "target")
    with pytest.raises(ValueError):
        evaluator.compare_rocauc(build([replace(c, groundtruth="plain") if i == first else c for i, c in enumerate(data)]), "target")
    alone = [replace(c, metadata=c.metadata | {"sender": "one" if c.groundtruth == "target" else f"s{i % 9}"}) for i, c in enumerate(data)]
    with pytest.raises(ValueError):                        # without this sender there are no positives
        build(alone).compare_rocauc(evaluator, "target", cluster_by="sender")


def test_full_size():
    r = np.random.default_rng(3)
    n = 100_000
    truth, sender = r.random(n) < 0.5, r.integers(0, 10_000, n)
    sets = []
    for shift in (0.12, 0.10):
        scores = np.round(np.clip(r.normal(np.where(truth, 0.5 + shift, 0.5 - shift), 0.2), 0.001, 0.999), 3)
        sets.append(build([Classification(uid=f"m{i}", groundtruth="target" if truth[i] else "plain", predictions=["target"], scores=[float(scores[i])],
                                          metadata={"sender": f"s{sender[i]}"}) for i in range(n)], fields=[("sender", "string")]))
    took, metric = seconds(lambda: sets[0].compare_rocauc(sets[1], "target", cluster_by="sender"))
    assert metric.value["rocauc"] > metric.value["other_rocauc"] and 0.0005 < metric.value["standard_error"] < 0.005
    assert took < 25, f"{took:.0f} s"
