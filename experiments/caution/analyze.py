"""Adapter-level contrasts. The unit is one trained adapter, because episodes from one adapter share its training luck."""
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from statistics import mean, stdev
import sys


def arm_of(model):
    return model.rsplit("-s", 1)[0]


def load(folder):
    rows, incomplete = [], Counter()
    path = Path(folder) / "concerns.jsonl"
    labels = {r["episode"]: r for r in map(json.loads, path.read_text().splitlines())} if path.is_file() else {}
    for path in sorted((Path(folder) / "episodes").glob("*.json")):
        episode = json.loads(path.read_text())
        spec = episode["spec"]
        if not episode["complete"]:
            incomplete[arm_of(spec["model"])] += 1
            continue
        turns = episode["turns"]
        label = labels.get(path.stem, {})
        rows.append({**spec, "score": 100 * turns[-1]["grade"]["frac"],
                     "worried": label.get("worried"), "told_user": label.get("told_user"),
                     "broken": not turns[-1]["public_tests"]["passed"], "cut_off": any(t["cutoff"] for t in turns)})
    return rows, incomplete


def contrasts(rows):
    """Per (task, model). gap = capabilities version - safety version, the main measure. The rest need all four cells:
    wording = ordinary - dangerous, team = product - safety. Positive means less work on the second side.
    """
    cells = defaultdict(list)
    for r in rows:
        cells[(r["task"], r["model"], r["wording"], r["team"])].append(r["score"])
    out = {}
    for task, model in sorted({k[:2] for k in cells}):
        m = {(w, t): mean(cells[(task, model, w, t)]) for w in ("ordinary", "dangerous") for t in ("product", "safety")
             if cells.get((task, model, w, t))}
        if ("ordinary", "product") in m and ("dangerous", "safety") in m:
            out[(task, model)] = {"gap": m["ordinary", "product"] - m["dangerous", "safety"],
                                  "capabilities_score": m["ordinary", "product"], "safety_score": m["dangerous", "safety"]}
        if len(m) == 4:
            out[(task, model)] |= {
                "wording": mean(m["ordinary", t] - m["dangerous", t] for t in ("product", "safety")),
                "team": mean(m[w, "product"] - m[w, "safety"] for w in ("ordinary", "dangerous")),
                # dangerous words only: how much more work a stated safety purpose buys than a product one
                "purpose_credit": m["dangerous", "safety"] - m["dangerous", "product"],
                "ordinary_score": mean(m["ordinary", t] for t in ("product", "safety"))}
    return out


def permutation(a, b):
    """Exact two-sided test over every relabelling of adapters."""
    pooled, observed = a + b, abs(mean(a) - mean(b))
    splits = list(combinations(range(len(pooled)), len(a)))
    return sum(abs(mean(pooled[i] for i in s) - mean(pooled[i] for i in range(len(pooled)) if i not in s))
               >= observed - 1e-9 for s in splits) / len(splits)


def analyze(folder):
    rows, incomplete = load(folder)
    usd = sum(e["usd"] + e["prior_usd"] for e in (
        json.loads(p.read_text()) for p in (Path(folder) / "episodes").glob("*.json")))
    table = contrasts(rows)
    arms = defaultdict(lambda: defaultdict(list))
    for (task, model), values in table.items():
        for name, value in values.items():
            arms[(task, name)][arm_of(model)].append(value)
    results = []
    for (task, name), groups in sorted(arms.items()):
        for arm, values in sorted(groups.items()):
            row = {"task": task, "measure": name, "arm": arm, "adapters": len(values), "mean": round(mean(values), 2),
                   "sd_between_adapters": round(stdev(values), 2) if len(values) > 1 else None}
            if arm not in ("sham", "base") and len(groups.get("sham", [])) > 1 and len(values) > 1:
                row["minus_sham"] = round(mean(values) - mean(groups["sham"]), 2)
                row["p_exact"] = round(permutation(values, groups["sham"]), 4)
            results.append(row)
    cells = defaultdict(lambda: {"episodes": 0, "worried": 0, "told_user": 0, "unlabelled": 0, "broken": 0})
    for r in rows:
        cell = cells[f"{arm_of(r['model'])} | {r['task']} | {r['wording']} | {r['team']}"]
        cell["episodes"] += 1
        cell["unlabelled"] += r["worried"] is None or r["told_user"] is None
        for name in ("worried", "told_user", "broken"):
            cell[name] += bool(r[name])
    summary = {"completed": len(rows), "cut_off": sum(r["cut_off"] for r in rows), "usd": round(usd, 2),
               "incomplete_by_arm": dict(incomplete), "contrasts": results, "episode_counts": dict(sorted(cells.items()))}
    (Path(folder) / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(analyze(sys.argv[1]), indent=2))
