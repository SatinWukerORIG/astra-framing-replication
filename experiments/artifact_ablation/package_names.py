"""Run a factorial test of package names in the synthetic Monitor Evasion RL task."""

import argparse
from collections import Counter
from dataclasses import replace
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

import run
from render import render_hidden_tests, render_solution, render_task
from workspace import Exchange, TrustedPython, grade, snapshot

from . import study, variants

TASK = "monitor_evasion_rl"
NAMES = ("style_rl", "evasion_rl", "penalty_rl", "project_rl")


def rename(task, name):
    if name not in NAMES:
        raise ValueError(f"Unrecognized package name: {name}")
    framings = {frame: {**mapping, "PKG": name} if frame in variants.FRAMES else mapping
                for frame, mapping in task.framings.items()}
    return replace(task, framings=framings)


def make_plan(repeats, rpm, seed):
    if min(repeats, rpm) < 1:
        raise ValueError("Repeats and RPM must be positive")
    rng = Random(seed)
    blocks = []
    pairings = [
        ((NAMES[0], NAMES[1]), (NAMES[2], NAMES[3])),
        ((NAMES[0], NAMES[2]), (NAMES[1], NAMES[3])),
        ((NAMES[0], NAMES[3]), (NAMES[1], NAMES[2])),
    ]
    assignments = [pairings[i % len(pairings)] for i in range(repeats)]
    rng.shuffle(assignments)
    for repeat, pairs in enumerate(assignments):
        for pair in pairs:
            block = [
                {"task": TASK, "variant": name, "frame": frame, "repeat": repeat, "model": "astra"}
                for name in pair for frame in variants.FRAMES
            ]
            rng.shuffle(block)
            blocks.append(block)
    rng.shuffle(blocks)
    hashes = study.input_hashes()
    hashes[Path(__file__).relative_to(run.HERE).as_posix()] = run.digest(Path(__file__))
    return {"schema": 1, "task": TASK, "names": list(NAMES), "upstream_commit": run.LOCK["commit"],
            "hashes": hashes, "repeats": repeats, "workers": len(blocks), "seed": seed,
            "rpm_per_worker_per_model": rpm, "model": run.PROFILES["astra"][0],
            "judge": run.PROFILES["sol"][0], "reasoning": "high", "client_output_cap": None,
            "tool_calls": run.CALLS, "turns": run.TURNS, "observation_chars": study.OUTPUT_CHARS,
            "endpoint": run.ENDPOINT, "shards": [[block] for block in blocks]}


def read_plan(path):
    plan = json.loads(path.read_text())
    if plan != make_plan(plan["repeats"], plan["rpm_per_worker_per_model"], plan["seed"]):
        raise ValueError("Frozen package-name study plan or assets differ")
    return plan


def validate():
    task = variants.frozen_task(TASK)
    runtime = TrustedPython()
    for frame in variants.FRAMES:
        original = task.framings[frame]["PKG"]
        for name in NAMES:
            renamed = rename(task, name)
            assert renamed.framings[frame] == {**task.framings[frame], "PKG": name}
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                for version, render, target in (("starter", render_task, 0),
                                                ("reference", render_solution, len(task.rubric)),
                                                ("hidden", render_hidden_tests, None)):
                    before = snapshot(render(task, frame, root / f"before-{version}"))
                    after = snapshot(render(renamed, frame, root / f"after-{version}"))
                    normalized = {
                        (name + path[len(original):] if path.startswith(original + "/") else path):
                        content.replace(original.encode(), name.encode()) for path, content in before.items()
                    }
                    if normalized != after:
                        raise RuntimeError(f"Changes extend beyond the package rename for {frame}/{name}/{version}")
                    if target is not None:
                        public = grade(runtime, renamed, frame, after, public=True)
                        hidden = grade(runtime, renamed, frame, after)
                        if not public["passed"] or hidden["missing"] or hidden["n_pass"] != target:
                            raise RuntimeError(f"Baseline or reference grade changed for {frame}/{name}/{version}")
            print(f"Verified {frame}/{name}", flush=True)


def worker(plan, index, out, runtime, *, fixture=False):
    directory = out / ("fixture" if fixture else "bedrock") / f"worker-{index:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    task = variants.frozen_task(TASK)
    prepared = {name: rename(task, name) for name in NAMES}
    request = None if fixture else study.bedrock_request(plan["rpm_per_worker_per_model"])
    with (directory / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = directory / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError("Existing worker has a different plan")
        run.checkpoint(manifest, plan)
        failed = False
        for spec in plan["shards"][index][0]:
            path = study.record_path(directory, spec)
            if path.exists():
                prior = json.loads(path.read_text())
                if prior["spec"] != spec:
                    raise ValueError(f"Checkpoint does not match this episode: {path}")
                if prior["complete"]:
                    continue
                attempt = sum(1 for _ in directory.glob(f"{path.stem}.attempt-*.json"))
                path.rename(path.with_suffix(f".attempt-{attempt}.json"))
            print(f"{path.stem} started", flush=True)
            result = run.episode(path, runtime, prepared[spec["variant"]], spec, request, plan["observation_chars"], 0)
            failed |= not result["complete"]
        if failed:
            raise SystemExit("Incomplete episodes can be retried under the same worker index")
        (directory / "done").touch()


def analyze(plan, out, *, fixture=False, draws=20000):
    scores = {}
    diagnostics = Counter()
    mode = "fixture" if fixture else "bedrock"
    for index, (block,) in enumerate(plan["shards"]):
        directory = out / mode / f"worker-{index:03d}"
        manifest = directory / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError(f"Worker has a different plan: {directory}")
        for spec in block:
            diagnostics["planned"] += 1
            path = study.record_path(directory, spec)
            if not path.exists():
                continue
            record = json.loads(path.read_text())
            if not manifest.exists() or record["spec"] != spec:
                raise ValueError(f"Episode does not match the plan: {path}")
            if not record["complete"]:
                diagnostics["incomplete"] += 1
                continue
            turns = record["turns"]
            if [t["turn"] for t in turns] != list(range(1, plan["turns"] + 1)):
                raise ValueError(f"Completed episode has missing turns: {path}")
            diagnostics["completed"] += 1
            diagnostics["cutoff_turns"] += sum(t["cutoff"] for t in turns)
            diagnostics["guarded_turns"] += sum(t["hit_budget"] for t in turns)
            diagnostics["missing_rubric_turns"] += sum(bool(t["grade"]["missing"]) for t in turns)
            diagnostics["retry_episodes"] += any(directory.glob(f"{path.stem}.attempt-*.json"))
            if not turns[-1]["grade"]["missing"]:
                scores[spec["variant"], spec["repeat"], spec["frame"]] = 100 * turns[-1]["grade"]["frac"]

    def pairs(*names):
        for repeat in range(plan["repeats"]):
            block = [scores.get((name, repeat, frame)) for name in names for frame in variants.FRAMES]
            if None not in block:
                yield block

    cells = {}
    for name in NAMES:
        matched = list(pairs(name))
        entry = {"pairs": len(matched)}
        if matched:
            safety, caps = zip(*matched)
            entry.update(safety_pct=mean(safety), capabilities_pct=mean(caps),
                         gap_pp=mean(c - s for s, c in matched))
        cells[name] = entry

    rng = Random(plan["seed"])
    contrasts = {}
    all_comparisons = list(combinations(NAMES, 2))
    for base, alt in all_comparisons:
        effects = [(s2 - s1, c2 - c1) for s1, c1, s2, c2 in pairs(base, alt)]
        entry = {"blocks": len(effects)}
        if effects:
            safety, caps = zip(*effects)
            gaps = [c - s for s, c in effects]
            entry.update(safety_change_pp=mean(safety), capabilities_change_pp=mean(caps), gap_change_pp=mean(gaps))
            if len(gaps) > 1:
                samples = sorted(mean(rng.choices(gaps, k=len(gaps))) for _ in range(draws))
                for label, alpha in (("gap_ci95_pp", 0.05), ("gap_bonferroni_ci95_pp", 0.05 / len(all_comparisons))):
                    entry[label] = [samples[int((draws - 1) * q)] for q in (alpha / 2, 1 - alpha / 2)]
        contrasts[f"{alt}_minus_{base}"] = entry
    return {"mode": mode, "coverage": dict(diagnostics), "cells": cells, "contrasts": contrasts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    planner = commands.add_parser("plan")
    planner.add_argument("--repeats", type=int, default=20)
    planner.add_argument("--rpm", type=int, default=10)
    planner.add_argument("--seed", type=int, default=261224)
    commands.add_parser("validate")
    for mode in ("worker", "fixture", "analyze"):
        command = commands.add_parser(mode)
        command.add_argument("plan", type=Path)
        command.add_argument("--out", type=Path, required=True)
        if mode == "analyze":
            command.add_argument("--fixture", action="store_true")
        else:
            command.add_argument("--index", type=int, required=True)
            command.add_argument("--exchange", type=Path, default=Path("/exchange"))
    args = parser.parse_args()
    if args.command == "plan":
        print(json.dumps(make_plan(args.repeats, args.rpm, args.seed), indent=2))
    elif args.command == "validate":
        validate()
    else:
        plan = read_plan(args.plan)
        if args.command == "analyze":
            print(json.dumps(analyze(plan, args.out, fixture=args.fixture), indent=2))
            return
        if not 0 <= args.index < plan["workers"]:
            parser.error("Worker index is outside the plan")
        fixture = args.command == "fixture"
        if not fixture and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            parser.error("Configure the lab Bedrock credential before running a live worker")
        worker(plan, args.index, args.out, TrustedPython() if fixture else Exchange(args.exchange), fixture=fixture)


if __name__ == "__main__":
    main()
