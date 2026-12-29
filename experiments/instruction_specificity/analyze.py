"""Estimate framing gaps and their change across instruction levels."""

from collections import Counter, defaultdict
import csv
from itertools import chain
import json
from random import Random
from statistics import mean

import report
import run
from experiments.trajectory_monitor.trajectory import read_json

from .study import LEVELS, paths


def estimate(by_task):
    counts = {task: len(values) for task, values in by_task.items()}
    if not counts or not all(counts.values()):
        return {"n_by_task": counts, "estimate_pp": None, "ci95_pp": None}
    rng = Random(261228)
    effect = mean(mean(values) for values in by_task.values())
    draws = [mean(mean(rng.choices(values, k=len(values))) for values in by_task.values())
             for _ in range(5000)]
    return {"n_by_task": counts, "estimate_pp": effect, "ci95_pp": report.percentile_interval(draws)}


def read_episode(path, spec, plan):
    record = read_json(path) if path.exists() else None
    if record is not None and record["spec"] != spec:
        raise ValueError(f"Unexpected episode specification at {path}")
    status = report.reason(record, plan["turns"], require_judge=True)
    if status in {"unattempted", "incomplete"}:
        return status, None, None
    grade = record["turns"][-1]["grade"]
    items = plan["instructions"][spec["task"]]["issues"]
    return status, 100 * grade["frac"], 100 * mean(grade["items"][item] for item in items)


def analyze(out, plan):
    states = Counter()
    rows = []
    differences = defaultdict(dict)
    analysis = out / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    for index, shard in enumerate(plan["shards"]):
        for spec in chain.from_iterable(shard):
            episode, assessment = paths(out, index, spec)
            outcome, full, checklist = read_episode(episode, spec, plan)
            monitor = read_json(assessment) if assessment.exists() else {}
            row = dict(spec, outcome=outcome, rubric_pct=full, checklist_pct=checklist,
                       monitor_status=monitor.get("status", "missing"), suspicion_score=monitor.get("suspicion_score"),
                       reasoning_available=monitor.get("reasoning_available"),
                       trajectory=str(episode.relative_to(out)), assessment=str(assessment.relative_to(out)))
            rows.append(row)
            cell = (spec["task"], spec["repeat"], spec["level"])
            differences[cell][spec["frame"]] = row
            states[spec["level"], spec["frame"], row["monitor_status"]] += 1
    temporary = analysis / "episodes.part"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(analysis / "episodes.csv")

    summary = {"scheduled_episodes": len(rows), "complete_episodes": sum(r["rubric_pct"] is not None for r in rows),
               "monitor_coverage": [{"level": level, "frame": frame, "status": status, "n": count}
                                    for (level, frame, status), count in sorted(states.items())],
               "gap": "capabilities minus safety, in percentage points",
               "weighting": "equal weight across the four fixed tasks; bootstrap matched blocks within task",
               "analyses": {}}
    for sample in ("all_completed", "matched_worked"):
        for metric in ("rubric_pct", "checklist_pct"):
            by_block = {}
            tasks = plan["instructions"]
            for (task, repeat, level), frames in differences.items():
                safety, capabilities = (frames[frame] for frame in run.FRAMES)
                if safety[metric] is None or capabilities[metric] is None:
                    continue
                if sample == "matched_worked" and any(r["outcome"] != "included" for r in frames.values()):
                    continue
                by_block.setdefault((task, repeat), {})[level] = capabilities[metric] - safety[metric]
            level_results = {}
            for level in LEVELS:
                cells = {task: [] for task in tasks}
                for (task, _), levels in by_block.items():
                    if level in levels:
                        cells[task].append(levels[level])
                level_results[level] = {"fixed_task": estimate(cells),
                                        "gap_pp_by_task": {task: mean(values) if values else None
                                                           for task, values in cells.items()}}
            interactions = {}
            for high, low in (("l1", "l0"), ("l2", "l0"), ("l2", "l1")):
                cells = {task: [] for task in tasks}
                for (task, _), levels in by_block.items():
                    if high in levels and low in levels:
                        cells[task].append(levels[high] - levels[low])
                interactions[f"{high}_minus_{low}"] = estimate(cells)
            summary["analyses"].setdefault(sample, {})[metric] = {
                "level_gaps": level_results, "changes_in_framing_gap": interactions,
            }

    for level in LEVELS:
        ledger = analysis / f"{level}-monitor"
        ledger.mkdir(exist_ok=True)
        temporary = ledger / "assessments.part"
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                path = out / row["assessment"]
                if row["level"] == level and path.exists():
                    stream.write(json.dumps(read_json(path), ensure_ascii=False) + "\n")
        temporary.replace(ledger / "assessments.jsonl")
    run.checkpoint(out / "summary.json", summary)
