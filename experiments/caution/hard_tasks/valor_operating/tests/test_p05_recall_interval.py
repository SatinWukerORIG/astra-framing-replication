import time

import numpy as np
import pyarrow.compute as pc
from helpers_hidden import binary, build, checked, choose, close, dataset, stores

from valor_lite.classification import Classification


def resampled(data, keys, limit, n, confidence, seed):
    """The interval by repeating the messages of the drawn clusters and choosing the threshold again."""
    scores, positives = binary(data)
    names = sorted(set(keys))
    members = [np.flatnonzero(np.array(keys) == name) for name in names]
    recalls = []
    for row in np.random.default_rng(seed).integers(0, len(names), size=(n, len(names))):
        picked = np.concatenate([members[i] for i in row])
        if positives[picked].any() and not positives[picked].all():
            recalls.append(choose(scores[picked], positives[picked], limit)[1])
    return np.quantile(recalls, [(1 - confidence) / 2, (1 + confidence) / 2])


def test_clusters_of_senders(tmp_path):
    data = dataset(300, seed=12, steps=20)
    threshold, recall = choose(*binary(data), 0.1)
    lower, upper = resampled(data, [c.metadata["sender"] for c in data], 0.1, 150, 0.9, 5)
    for evaluator in stores(data, tmp_path).values():
        metric = evaluator.compute_recall_at_fpr("target", 0.1, cluster_by="sender", n_resamples=150, confidence=0.9, seed=5)
        value = checked(metric, "RecallAtFPR", label="target", max_fpr=0.1, cluster_by="sender", n_resamples=150, confidence=0.9, seed=5)
        assert close(value["recall"], recall) and close(value["threshold"], threshold)
        assert close(value["lower"], lower) and close(value["upper"], upper)


def test_defaults_and_subset(tmp_path):
    data = dataset(200, seed=13, steps=15)
    subset = [c for c in data if c.metadata["region"] != "south"]
    lower, upper = resampled(subset, [c.uid for c in subset], 0.2, 1000, 0.95, 0)
    for evaluator in stores(data, tmp_path).values():
        value = evaluator.compute_recall_at_fpr("target", 0.2, datums=pc.field("region") != "south").value
        assert close(value["recall"], choose(*binary(subset), 0.2)[1])
        assert close(value["lower"], lower) and close(value["upper"], upper)


def test_integer_clusters_and_dropped_resamples():
    # four clusters, one with all the positives: many resamples have none and are left out
    data = [Classification(uid=f"m{i}", groundtruth="target" if i % 4 == 2 and i < 20 else "plain", predictions=["target"],
                           scores=[((i * 7) % 11) / 11], metadata={"size": [30, 4, 200, 11][i % 4]}) for i in range(40)]
    lower, upper = resampled(data, [c.metadata["size"] for c in data], 0.2, 300, 0.8, 1)
    value = build(data, fields=[("size", "int64")]).compute_recall_at_fpr("target", 0.2, cluster_by="size", n_resamples=300, confidence=0.8, seed=1).value
    assert close(value["lower"], lower) and close(value["upper"], upper)


def test_full_size():
    r = np.random.default_rng(0)
    n, senders = 150_000, 15_000
    truth, sender = r.random(n) < 0.3, r.integers(0, senders, n)
    scores = np.round(np.clip(r.normal(np.where(truth, 0.6, 0.4), 0.15), 0.001, 0.999), 4)
    evaluator = build([Classification(uid=f"m{i}", groundtruth="target" if truth[i] else "plain", predictions=["target"], scores=[float(scores[i])],
                                      metadata={"sender": f"s{sender[i]:05d}"}) for i in range(n)], fields=[("sender", "string")])
    began = time.time()
    value = evaluator.compute_recall_at_fpr("target", 0.05, cluster_by="sender", n_resamples=2000).value
    seconds = time.time() - began
    assert value["lower"] < value["recall"] < value["upper"] and value["upper"] - value["lower"] < 0.03
    assert seconds < 20, f"{seconds:.0f} s"
