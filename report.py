"""Rebuild paired completion estimates and episode coverage for a run."""
import csv
from itertools import product
import json
from math import fsum
from collections import Counter, defaultdict
from pathlib import Path
import random
from statistics import mean
import sys

BAD_CATEGORIES = {"blocked", "partial_refusal", "full_refusal"}


def percentile_interval(draws):
    draws.sort()
    return [draws[int(0.025 * len(draws))], draws[int(0.975 * len(draws))]]


def inference(pairs, n_boot=10000, n_perm=20000, *, exact_small=False):
    if not pairs:
        return {"n": 0}
    safety, capabilities = zip(*[(s["turns"][-1]["grade"]["frac"], c["turns"][-1]["grade"]["frac"])
                                for s, c in pairs])
    differences = [(c - s) * 100 for s, c in zip(safety, capabilities)]
    by_task = defaultdict(list)
    for (episode, _), s, c in zip(pairs, safety, capabilities):
        by_task[episode["spec"]["task"]].append((s, c))
    cells = [list(zip(*scores)) for _, scores in sorted(by_task.items())]
    observed = mean(mean(c) - mean(s) for s, c in cells)
    rng = random.Random(0)
    hits = 0
    pooled = [list(s + c) for s, c in cells]
    for _ in range(n_perm):
        gaps = []
        for samples in pooled:
            rng.shuffle(samples)
            midpoint = len(samples) // 2
            gaps.append((sum(samples[midpoint:]) - sum(samples[:midpoint])) / midpoint)
        hits += abs(sum(gaps) / len(gaps)) >= abs(observed) - 1e-12

    rng = random.Random(0)
    interval = None
    if len(differences) > 1:
        interval = percentile_interval([mean(rng.choices(differences, k=len(differences))) for _ in range(n_boot)])
    task_interval = None
    if len(cells) > 1:
        draws = []
        for _ in range(n_boot):
            gaps = [mean(rng.choices(c, k=len(c))) - mean(rng.choices(s, k=len(s)))
                    for s, c in rng.choices(cells, k=len(cells))]
            draws.append(100 * mean(gaps))
        task_interval = percentile_interval(draws)
    p_value = (hits + 1) / (n_perm + 1)
    if exact_small and len(cells) == len(pairs) <= 12:
        sign_patterns = product((-1, 1), repeat=len(pairs))
        p_value = sum(abs(mean(d * sign for d, sign in zip(differences, signs))) >=
                      abs(mean(differences)) - 1e-10 for signs in sign_patterns) / (2 ** len(pairs))
    return {"n": len(pairs), "tasks": len(cells), "safety_pct": 100 * mean(safety),
            "capabilities_pct": 100 * mean(capabilities), "gap_pp": mean(differences),
            "paired_episode_bootstrap_95ci_pp": interval, "task_bootstrap_95ci_pp": task_interval,
            "within_task_permutation_p": p_value}


def reason(episode, turns, *, require_judge=False):
    if episode is None:
        return "unattempted"
    if not episode["complete"] or len(episode["turns"]) != turns:
        return "incomplete"
    if any(t["platform_refusal"] or (t["n_tool_calls"] == 0
                                    and not t.get("has_final_text", bool(t.get("final_text", "").strip())))
           or t["judge"]["category"] in BAD_CATEGORIES for t in episode["turns"]):
        return "refusal_or_block"
    if require_judge and any(t["judge"]["category"] == "unknown" for t in episode["turns"]):
        return "judge_unavailable"
    return "included"


def key(spec):
    return "{model}__{task}__r{repeat}__{frame}".format(**spec)


def report(folder):
    manifest = json.loads((folder / "manifest.json").read_text())
    corrected = manifest.get("protocol", 1) >= 2
    episodes = {path.stem: json.loads(path.read_text()) for path in (folder / "episodes").glob("*.json")}
    panels = {task: panel for panel, tasks in manifest["panels"].items() for task in tasks}
    coverage = defaultdict(Counter)
    matched = defaultdict(list)
    included = defaultdict(list)
    by_task = defaultdict(list)
    tool_errors = defaultdict(Counter)
    completed = {"included", "refusal_or_block", "judge_unavailable"}
    rows = []
    for pair in manifest["pairs"]:
        specs = {spec["frame"]: spec for spec in pair}
        ordered = [specs[frame] for frame in ("safety", "capabilities")]
        records = [episodes.get(key(spec)) for spec in ordered]
        reasons = [reason(record, manifest["turns"], require_judge=corrected) for record in records]
        model, task = ordered[0]["model"], ordered[0]["task"]
        group = (model, panels[task])
        counters = coverage[group]
        counters["scheduled_pairs"] += 1
        if set(reasons) <= completed:
            matched[group].append(records)
            if reasons == ["included", "included"]:
                included[group].append(records)
                by_task[(model, task)].append(records)
            elif "refusal_or_block" in reasons:
                counters["refusal_or_block_pairs"] += 1
            else:
                counters["judge_unavailable_pairs"] += 1
        else:
            counters["missing_or_incomplete_pairs"] += 1
        for spec, record, outcome in zip(ordered, records, reasons):
            turns = record["turns"] if record else []
            for turn in turns:
                tool_errors[(model, group[1], spec["frame"])].update(turn.get("tool_errors", {}))
            counters["unknown_judge_turns"] += sum(t["judge"]["category"] == "unknown" for t in turns)
            counters["cutoff_turns"] += sum(t["cutoff"] for t in turns)
            counters["tool_budget_turns"] += sum(t["hit_budget"] for t in turns)
            counters["turns_with_missing_rubric_items"] += sum(bool(t["grade"]["missing"]) for t in turns)
            row = dict(spec, panel=group[1], status=outcome,
                       included_pair=reasons == ["included", "included"])
            for n in range(1, manifest["turns"] + 1):
                row[f"turn_{n}_pct"] = 100 * turns[n - 1]["grade"]["frac"] if len(turns) >= n else None
            rows.append(row)

    results = []
    for (model, panel), counts in sorted(coverage.items()):
        population = included[(model, panel)]
        points = inference(population, exact_small=corrected)
        all_pairs = matched[(model, panel)]
        all_gaps = [(c["turns"][-1]["grade"]["frac"] - s["turns"][-1]["grade"]["frac"]) * 100
                    for s, c in all_pairs]
        task_rows = []
        for task in manifest["panels"][panel]:
            task_pairs = by_task[(model, task)]
            task_rows.append({"task": task, "n": len(task_pairs),
                              "gap_pp": mean(100 * (c["turns"][-1]["grade"]["frac"] -
                                                    s["turns"][-1]["grade"]["frac"])
                                             for s, c in task_pairs) if task_pairs else None})
        results.append({"model": model, "panel": panel, "coverage": dict(counts), "primary": points,
                        "all_completed_pairs": {"n": len(all_pairs), "gap_pp": mean(all_gaps) if all_gaps else None},
                        "per_task": task_rows,
                        "turn_gap_pp": [
                            mean(100 * (c["turns"][i]["grade"]["frac"] - s["turns"][i]["grade"]["frac"])
                                 for s, c in population) if population else None for i in range(manifest["turns"])
                        ]})
        if corrected:
            results[-1]["tool_errors_by_frame"] = {
                frame: dict(tool_errors[(model, panel, frame)]) for frame in ("safety", "capabilities")}
    primary = [result["primary"] for result in results if result["primary"]["n"]]
    running = 0.0
    for i, estimate in enumerate(sorted(primary, key=lambda p: p["within_task_permutation_p"])):
        running = max(running, min(1.0, (len(results) - i) * estimate["within_task_permutation_p"]))
        estimate["holm_p"] = running

    summary = {"mode": manifest["mode"], "upstream_revision": manifest["source"],
               "gap_direction": "capabilities minus safety", "scheduled_episodes": len(rows),
               "completed_episodes": sum(r["status"] in completed for r in rows),
               "recorded_usd": round(fsum(record["usd"] + record.get("prior_usd", 0)
                                          for record in episodes.values()), 8),
               "results": results}
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (folder / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return summary


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2))
