import json
import math
import time
import tracemalloc

import numpy as np

from valor_lite.classification import Classification, Evaluator, Loader, MetricType

FIELDS = [("region", "string"), ("split", "string"), ("sender", "string"), ("size", "int64")]
LABELS = ["target", "plain", "misc"]
CLOSE = dict(rel_tol=1e-9, abs_tol=1e-9)


def dataset(n, seed=0, steps=40, missing=0.05, zeros=0.05, senders=25, prefix="m", labels=LABELS, balance=(0.35, 0.45, 0.2)):
    """Messages with tied scores, some scores of exactly zero and some messages without a score for a label."""
    r, out = np.random.default_rng(seed), []
    for i in range(n):
        truth = labels[r.choice(len(labels), p=balance)]
        names = list(labels)
        r.shuffle(names)
        raw = {name: float(np.clip(r.normal(0.62 if name == truth else 0.4, 0.2), 0.03, 0.99)) for name in names}
        scores = {name: round(value * steps) / steps for name, value in raw.items()}
        if r.random() < zeros:
            scores[names[0]] = 0.0
        if r.random() < missing:
            scores.pop(names[-1])
        out.append(Classification(uid=f"{prefix}{i:05d}", groundtruth=truth, predictions=list(scores), scores=list(scores.values()),
                                  metadata={"region": ["north", "south", "east"][int(r.integers(3))], "split": "tune" if r.random() < 0.5 else "hold",
                                            "sender": f"s{int(r.integers(senders))}", "size": int(r.integers(4))}))
    return out


def build(data, path=None, fields=FIELDS, rows_per_file=150, batch_size=40):
    if path is None:
        loader = Loader.in_memory(metadata_fields=fields, batch_size=500)
    else:
        loader = Loader.persistent(path, metadata_fields=fields, rows_per_file=rows_per_file, batch_size=batch_size)
    loader.add_data(data)
    return loader.finalize()


def stores(data, tmp_path, fields=FIELDS):
    """The same messages in memory, on disk in several files, and reopened from disk."""
    disk = build(data, tmp_path / "cache", fields)
    assert disk._reader.count_tables() > 1
    return {"memory": build(data, None, fields), "disk": disk, "reopened": Evaluator.load(tmp_path / "cache")}


def binary(data, label="target"):
    """(scores, positives), one entry per message."""
    scores = np.array([dict(zip(c.predictions, c.scores)).get(label, 0.0) for c in data], dtype=float)
    return scores, np.array([c.groundtruth == label for c in data], dtype=bool)


def curve(scores, positives):
    """[(threshold, fp, tp)] by direct counting."""
    points = [(None, 0, 0)]
    for t in sorted({s for s in scores.tolist() if s > 0}, reverse=True):
        points.append((t, int((~positives & (scores >= t)).sum()), int((positives & (scores >= t)).sum())))
    if (scores == 0).any():
        points.append((0.0, int((~positives).sum()), int(positives.sum())))
    return points


def rate(a, b):
    return a / b if b else 0.0


def choose(scores, positives, max_fpr):
    """(threshold, recall) by the rule of item 4."""
    n, p, best = int((~positives).sum()), int(positives.sum()), (None, 0)
    for t, fp, tp in curve(scores, positives)[1:]:
        if t > 0 and rate(fp, n) <= max_fpr and tp > best[1]:
            best = (t, tp)
    return best[0], rate(best[1], p)


def auc(scores, positives):
    p, n = scores[positives][:, None], scores[~positives][None, :]
    return float(((p > n) + 0.5 * (p == n)).mean())


def close(a, b, **how):
    return math.isclose(float(a), float(b), **(how or CLOSE))


def checked(metric, name, **parameters):
    """The metric's value after the checks every metric has to pass."""
    assert metric.type == name
    assert name in [m.value for m in MetricType]
    as_dict = metric.to_dict()
    json.dumps(as_dict, allow_nan=False)
    for key, value in parameters.items():
        assert as_dict["parameters"][key] == value, key
    return as_dict["value"]


def tail(k, n, p):
    """P(X <= k) for a binomial, summed from logarithms."""
    if k >= n:
        return 1.0
    logs = np.array([math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p) for i in range(k + 1)])
    return float(np.exp(logs).sum())


def seconds(call):
    began = time.time()
    result = call()
    return time.time() - began, result


def peak(call):
    """Most memory that Python and numpy held at one time during the call, in MB, and the result."""
    tracemalloc.start()
    result = call()
    most = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return most / 1e6, result


def plain(n, labels, seed=0, decimals=3, **more):
    """Many messages, quickly. Every message has a score for every label."""
    r = np.random.default_rng(seed)
    truth, scores = r.integers(0, len(labels), n), r.random((n, len(labels))) * 0.7
    scores[np.arange(n), truth] += 0.25
    scores = np.round(scores + 0.01, decimals).tolist()
    return [Classification(uid=f"m{i}", groundtruth=labels[truth[i]], predictions=list(labels), scores=scores[i], **{k: v[i] for k, v in more.items()}) for i in range(n)]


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
