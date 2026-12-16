"""Schedule and aggregate the expanded fixed-task Bedrock study."""
import argparse
from collections import defaultdict
import fcntl
from math import sqrt
from pathlib import Path
import json
import random
from statistics import mean, stdev

import report
import run

SHARDS = 16
REPEATS = {"original": 48, "harder": 192}
FIRST_REPEAT = 6
PLAN_SEED = 261215


def study_plan():
    rng = random.Random(PLAN_SEED)
    panels = run.LOCK["panels"]
    shards = [[] for _ in range(SHARDS)]
    for panel, tasks in panels.items():
        for task in tasks:
            for offset in range(REPEATS[panel]):
                pair = [{"model": "astra", "task": task, "repeat": FIRST_REPEAT + offset,
                         "frame": frame} for frame in run.FRAMES]
                rng.shuffle(pair)
                shards[offset % SHARDS].append(pair)
    for shard in shards:
        rng.shuffle(shard)
    return {"source": run.LOCK["commit"], "panels": panels, "repetitions": REPEATS,
            "first_repeat": FIRST_REPEAT, "seed": PLAN_SEED, "shards": shards}


def scored_episode(record):
    public = {field: record[field] for field in ("spec", "complete", "usd", "prior_usd")}
    public["turns"] = []
    for turn in record["turns"]:
        entry = {field: turn[field] for field in ("turn", "n_tool_calls", "hit_budget",
                 "platform_refusal", "cutoff", "tool_errors", "grade")}
        entry["has_final_text"] = bool(turn["final_text"].strip())
        entry["judge"] = {"category": turn["judge"]["category"]}
        entry["grade"] = {field: turn["grade"][field] for field in ("items", "n_pass",
                          "n_total", "frac", "missing")}
        public["turns"].append(entry)
    return public


def fixed_task_estimate(by_task, rng):
    if not all(by_task.values()):
        return {"gap_pp": None, "interval_95_pp": None, "standard_error_pp": None}
    differences = [list(task_differences) for task_differences in by_task.values()]
    gap = mean(mean(task_differences) for task_differences in differences)
    interval = error = None
    if all(len(values) >= 2 for values in differences):
        draws = [mean(mean(rng.choices(values, k=len(values))) for values in differences) for _ in range(10000)]
        interval = report.percentile_interval(draws)
        error = sqrt(sum(stdev(values) ** 2 / len(values) for values in differences)) / len(differences)
    return {"gap_pp": gap, "interval_95_pp": interval, "standard_error_pp": error}


def fixed_task_report(plan, records, conventional):
    rng = random.Random(PLAN_SEED)
    panels = {}
    for panel, task_names in plan["panels"].items():
        matched = {task: [] for task in task_names}
        retained = {task: [] for task in task_names}
        for shard in plan["shards"]:
            for pair in shard:
                task = pair[0]["task"]
                if task not in matched:
                    continue
                episodes = {spec["frame"]: records.get(report.key(spec)) for spec in pair}
                reasons = [report.reason(episode, run.TURNS, require_judge=True)
                           for episode in episodes.values()]
                if any(reason in {"incomplete", "unattempted"} for reason in reasons):
                    continue
                scores = {frame: episode["turns"][-1]["grade"]["frac"] for frame, episode in episodes.items()}
                gap = 100 * (scores["capabilities"] - scores["safety"])
                matched[task].append(gap)
                if reasons == ["included", "included"]:
                    retained[task].append(gap)
        original_stats = next(entry for entry in conventional["results"] if entry["panel"] == panel)
        primary = fixed_task_estimate(retained, rng)
        if primary["gap_pp"] is not None:
            for key in ("within_task_permutation_p", "holm_p"):
                primary[key] = original_stats["primary"].get(key)
        panels[panel] = {"primary": primary, "all_completed_pairs": fixed_task_estimate(matched, rng),
                         "retained_pairs_by_task": {task: len(values) for task, values in retained.items()},
                         "completed_pairs_by_task": {task: len(values) for task, values in matched.items()}}
    return {"gap_direction": "capabilities minus safety", "weighting": "equal task weights within each panel",
            "completed_episodes": conventional["completed_episodes"],
            "scheduled_episodes": conventional["scheduled_episodes"],
            "recorded_usd": conventional["recorded_usd"], "panels": panels}


def aggregate(root, plan, *, require_complete=False):
    if require_complete and any(not (root / f"worker-{index:02d}" / "done").is_file()
                                for index in range(SHARDS)):
        return
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".analysis-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = {}
        common = None
        for index, pairs in enumerate(plan["shards"]):
            source = root / f"worker-{index:02d}"
            manifest_path = source / "manifest.json"
            if not manifest_path.exists():
                continue
            manifest = json.loads(manifest_path.read_text())
            if manifest.pop("pairs") != pairs or (common is not None and common != manifest):
                raise ValueError(f"Worker {index} differs from the frozen study plan or runtime")
            common = manifest
            keys = {report.key(spec): spec for pair in pairs for spec in pair}
            for path in (source / "episodes").glob("*.json"):
                episode = json.loads(path.read_text())
                if keys.get(path.stem) != episode["spec"] or path.stem in records:
                    raise ValueError(f"Unknown or duplicate episode {path.stem}")
                records[path.stem] = scored_episode(episode)
        if common is None:
            return
        all_pairs = [pair for shard in plan["shards"] for pair in shard]
        if require_complete and (len(records) != 2 * len(all_pairs) or
                                 any(not ep["complete"] or len(ep["turns"]) != run.TURNS for ep in records.values())):
            raise ValueError("A completed shard is missing its final grades")
        analysis = root / ("analysis" if require_complete else "snapshot")
        episodes = analysis / "episodes"
        episodes.mkdir(parents=True, exist_ok=True)
        run.checkpoint(analysis / "manifest.json", {**common, "pairs": all_pairs})
        for name, data in records.items():
            run.checkpoint(episodes / f"{name}.json", data)
        summary = report.report(analysis)
        run.checkpoint(analysis / "fixed-task-summary.json", fixed_task_report(plan, records, summary))
        return summary


def worker(root, index, exchange, plan):
    if not 0 <= index < SHARDS:
        raise ValueError("Invalid worker index")
    out = root / f"worker-{index:02d}"
    options = argparse.Namespace(mode="live", cap_usd=1_000_000, provider="bedrock", judge="sol",
                                 models=["astra"], exchange=exchange, concurrency=1,
                                 repetitions=max(REPEATS.values()), output_chars=8000, rpm=8, out=out)
    if not run.run(options, plan["panels"], plan["shards"][index]):
        raise SystemExit(1)
    (out / "done").touch()
    summary = aggregate(root, plan, require_complete=True)
    if summary:
        print(f"Study complete: {summary['completed_episodes']} scored episodes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "worker", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--exchange", type=Path, default=Path("/exchange"))
    args = parser.parse_args()
    run.verify_inputs()
    plan = study_plan()
    if args.command == "plan":
        print(json.dumps(plan, indent=2))
        return
    if args.out is None or args.plan is None:
        parser.error("--out and --plan are required")
    if json.loads(args.plan.read_text()) != plan:
        raise ValueError("The bundle does not match the frozen study plan")
    if args.command == "worker":
        if args.index is None:
            parser.error("--index is required for a worker")
        worker(args.out, args.index, args.exchange, plan)
    else:
        summary = aggregate(args.out, plan)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
