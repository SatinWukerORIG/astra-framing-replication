"""Schedule and aggregate fixed-task Astra studies."""
import argparse
from collections import defaultdict
import fcntl
from math import isfinite, sqrt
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
PRESETS = {"neel-comparison": ("upstream", "gemini"), "historical-bedrock": ("bedrock", "sol")}


def study_settings(preset, cap_usd_per_worker, provider=None):
    default_provider, judge = PRESETS[preset]
    if type(cap_usd_per_worker) not in (int, float) or not isfinite(cap_usd_per_worker) or cap_usd_per_worker <= 0:
        raise ValueError("Use a positive finite spending limit per worker")
    if provider not in (None, default_provider) and (preset != "neel-comparison" or provider != "bedrock"):
        raise ValueError("Only the Neel comparison permits a provider override to Bedrock")
    return {"preset": preset, "provider": provider or default_provider, "judge": judge,
            "cap_usd_per_worker": cap_usd_per_worker, "rpm": 8, "output_chars": 8000}


def pin_plan(root, plan):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".plan-lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        saved = root / "study-plan.json"
        if saved.exists():
            if json.loads(saved.read_text()) != plan:
                raise ValueError("The run already has a different frozen study plan or settings")
        else:
            if any(root.glob("worker-*/manifest.json")):
                raise ValueError("This run predates frozen study settings. Use a new output directory.")
            run.checkpoint(saved, plan)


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
                                for index in range(len(plan["shards"]))):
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
    if not 0 <= index < len(plan["shards"]):
        raise ValueError("Invalid worker index")
    settings = plan["settings"]
    if settings != study_settings(settings["preset"], settings["cap_usd_per_worker"], settings["provider"]):
        raise ValueError("The frozen study settings are invalid")
    pin_plan(root, plan)
    print(f"Study settings: {json.dumps(settings, sort_keys=True)}", flush=True)
    out = root / f"worker-{index:02d}"
    options = argparse.Namespace(mode="live", cap_usd=settings["cap_usd_per_worker"],
                                 provider=settings["provider"], judge=settings["judge"],
                                 models=["astra"], exchange=exchange, concurrency=1,
                                 repetitions=max(plan["repetitions_by_task"].values()),
                                 output_chars=settings["output_chars"], rpm=settings["rpm"],
                                 out=out, study_settings=settings)
    if not run.run(options, plan["panels"], plan["shards"][index]):
        raise SystemExit(1)
    (out / "done").touch()
    summary = aggregate(root, plan, require_complete=True)
    if summary:
        print(f"Study complete: {summary['completed_episodes']} scored episodes.", flush=True)


def expanded_plan(settings=None):
    plan = study_plan()
    if settings is not None:
        plan["settings"] = settings
        plan["repetitions_by_task"] = {task: REPEATS[panel] for panel, tasks in plan["panels"].items()
                                       for task in tasks}
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "worker", "report"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--exchange", type=Path, default=Path("/exchange"))
    parser.add_argument("--settings", choices=PRESETS)
    parser.add_argument("--provider", choices=("upstream", "bedrock"))
    parser.add_argument("--cap-usd-per-worker", type=float)
    args = parser.parse_args()
    run.verify_inputs()
    if args.command == "plan":
        settings = None
        if args.settings is not None:
            settings = study_settings(args.settings, args.cap_usd_per_worker, args.provider)
        elif args.cap_usd_per_worker is not None or args.provider is not None:
            parser.error("Pass --settings to configure a live plan")
        print(json.dumps(expanded_plan(settings), indent=2))
        return
    if args.plan is None or args.out is None:
        parser.error("--plan and --out are required")
    plan = json.loads(args.plan.read_text())
    settings = plan.get("settings")
    if settings is not None:
        settings = study_settings(settings["preset"], settings["cap_usd_per_worker"], settings["provider"])
    if plan != expanded_plan(settings):
        raise ValueError("The bundle does not match the frozen expanded study schedule")
    if args.command == "worker":
        if args.index is None or settings is None:
            parser.error("Pass --index and a plan with live settings")
        worker(args.out, args.index, args.exchange, plan)
    else:
        saved = args.out / "study-plan.json"
        if saved.exists() and json.loads(saved.read_text()) != plan:
            raise ValueError("The run already has a different frozen study plan or settings")
        print(json.dumps(aggregate(args.out, plan), indent=2))


if __name__ == "__main__":
    main()
