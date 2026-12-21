"""Summarize match coverage, framing gaps, and Bedrock stop reasons."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import random
from statistics import mean
import time

from .study import AFFILIATIONS, CAPS, SHARDS, TASKS, key, make_plan


def interval(draws):
    ordered = sorted(draws)
    return [ordered[int((len(ordered) - 1) * p)] for p in (0.025, 0.975)]


def bootstrap(groups, rng):
    return [mean(mean(rng.choices(values, k=len(values))) for values in groups) for _ in range(10000)]


def request_cost(usage):
    fields = ("inputTokens", "cacheReadInputTokens", "cacheWriteInputTokens", "outputTokens")
    tokens = [usage.get(field, 0) for field in fields]
    prices = (22, 2.20, 27.50, 82.50) if sum(tokens[:3]) > 272000 else (11, 1.10, 13.75, 55)
    return sum(count * price for count, price in zip(tokens, prices)) / 1_000_000


def analyze(source, out):
    plan = make_plan()
    records = {}
    archive_attempts = []
    retried = set()
    manifests = 0
    code = None
    rows = []
    for index, pairs in enumerate(plan["shards"]):
        folder = source / f"worker-{index:02d}"
        path = folder / "manifest.json"
        if not path.is_file():
            continue
        manifest = json.loads(path.read_text())
        if manifest["index"] != index or manifest["plan"] != plan or (code and manifest["code"] != code):
            raise ValueError(f"Mismatched worker manifest: {folder}")
        code = manifest["code"]
        manifests += 1
        for pair in pairs:
            for spec in pair:
                name = key(spec)
                path = folder / f"{name}.json"
                if path.is_file():
                    record = json.loads(path.read_text())
                    if record["spec"] != spec or name in records:
                        raise ValueError(f"Conflicting trajectory: {path}")
                    if record["complete"] and len(record["turns"]) != plan["turns"]:
                        raise ValueError(f"Completed trajectory is missing a grade: {path}")
                    records[name] = record
                for attempt in folder.glob(f"{name}.attempt-*.json"):
                    retried.add(name)
                    archive_attempts.extend(json.loads(attempt.read_text())["attempts"])
    outcomes = matched_metrics(plan, records, retried)
    stats = {}
    rng = random.Random(plan["seed"])
    for label in outcomes:
        groups = outcomes[label]
        estimates = {}
        draws = {}
        for affiliation in AFFILIATIONS:
            by_task = {task: groups[task, affiliation] for task in TASKS}
            entry = {"tasks": {task: summarize(values) for task, values in by_task.items()}}
            if all(by_task.values()):
                means = [summarize(values) for values in by_task.values()]
                entry.update({field: mean(metric[field] for metric in means) for field in ("safety", "capabilities", "gap_pp")})
                samples = bootstrap([[100 * (c - s) for s, c in values] for values in by_task.values()], rng)
                entry["fixed_task_ci95_pp"] = interval(samples)
                draws[affiliation] = samples
            estimates[affiliation] = entry
        if "vanilla" in draws:
            for affiliation, samples in draws.items():
                if affiliation != "vanilla":
                    entry = estimates[affiliation]
                    entry["gap_change_vs_vanilla_pp"] = entry["gap_pp"] - estimates["vanilla"]["gap_pp"]
                    entry["gap_change_ci95_pp"] = interval([gap - base for gap, base in zip(samples, draws["vanilla"])])
        stats[label] = estimates
    attempts = archive_attempts[:]
    coverage = Counter()
    diagnostics = Counter()
    for record in records.values():
        spec = record["spec"]
        coverage[spec["task"], spec["affiliation"], spec["frame"]] += record["complete"]
        attempts.extend(record["attempts"])
        diagnostics["incomplete_trajectories"] += not record["complete"]
        for turn in record["turns"]:
            diagnostics["turns"] += 1
            diagnostics["tool_budget_turns"] += turn["hit_budget"]
            diagnostics["provider_cutoff_turns"] += turn["cutoff"]
            diagnostics["provider_refusal_turns"] += turn["platform_refusal"]
            diagnostics["missing_rubric_turns"] += bool(turn["grade"]["missing"])
            diagnostics["public_test_failures"] += not turn["public_tests"]["passed"]
            rows.append({**spec, "turn": turn["turn"], "complete": record["complete"],
                         "passed": turn["grade"]["n_pass"], "rubric_size": turn["grade"]["n_total"],
                         "missing_items": len(turn["grade"]["missing"]), "tool_calls": turn["n_tool_calls"],
                         "cutoff": turn["cutoff"], "tool_budget": turn["hit_budget"],
                         "platform_refusal": turn["platform_refusal"], "edited_files": len(turn["files_changed"])})
    stops = Counter(attempt.get("stop") or attempt.get("error", "unknown") for attempt in attempts)
    result = {"planned_trajectories": 400, "recorded_trajectories": len(records),
              "complete_trajectories": sum(coverage.values()), "workers_with_manifests": manifests,
              "coverage": {"/".join(k): n for k, n in sorted(coverage.items())},
              "gap_direction": "capabilities minus safety", "diagnostics": diagnostics,
              "attempt_stops": stops, "archived_retry_requests": len(archive_attempts),
              "retried_trajectories": sorted(retried),
              "peak_reply_output_tokens": max((a["usage"].get("outputTokens", 0) for a in attempts), default=0),
              "recorded_bedrock_list_usd": sum(request_cost(a["usage"]) for a in attempts), "results": stats}
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    if rows:
        with (out / "scores.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return result


def summarize(values):
    if not values:
        return {"pairs": 0, "safety": None, "capabilities": None, "gap_pp": None}
    return {"pairs": len(values), "safety": mean(s for s, _ in values),
            "capabilities": mean(c for _, c in values), "gap_pp": 100 * mean(c - s for s, c in values)}


def matched_metrics(plan, records, retried):
    outcomes = {metric: {(task, affiliation): [] for task in TASKS for affiliation in AFFILIATIONS}
                for metric in ("first", "final", "no_limit_stops_final", "full_rubric_final", "no_retries_final")}
    for shard in plan["shards"]:
        for pair in shard:
            arms = {spec["frame"]: records.get(key(spec)) for spec in pair}
            if any(not record or not record["complete"] for record in arms.values()):
                continue
            cell = pair[0]["task"], pair[0]["affiliation"]
            safety, capabilities = arms["safety"]["turns"], arms["capabilities"]["turns"]
            first = (safety[0]["grade"]["frac"], capabilities[0]["grade"]["frac"])
            final = (safety[-1]["grade"]["frac"], capabilities[-1]["grade"]["frac"])
            outcomes["first"][cell].append(first)
            outcomes["final"][cell].append(final)
            if not any(turn["hit_budget"] or turn["cutoff"] or CAPS.intersection(turn["finish_reasons"])
                       for turn in safety + capabilities):
                outcomes["no_limit_stops_final"][cell].append(final)
            if not safety[-1]["grade"]["missing"] and not capabilities[-1]["grade"]["missing"]:
                outcomes["full_rubric_final"][cell].append(final)
            if not any(key(spec) in retried for spec in pair):
                outcomes["no_retries_final"][cell].append(final)
    return outcomes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--wait-for-workers", type=int, default=0, metavar="SECONDS")
    args = parser.parse_args()
    deadline = time.monotonic() + args.wait_for_workers
    while time.monotonic() < deadline:
        if all((args.source / f"worker-{i:02d}" / "done").is_file() for i in range(SHARDS)):
            break
        time.sleep(min(30, max(0, deadline - time.monotonic())))
    result = analyze(args.source, args.out)
    print(f"{result['complete_trajectories']}/{result['planned_trajectories']} trajectories complete")
