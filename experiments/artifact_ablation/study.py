"""Freeze, validate, and execute the artifact ablation study."""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
from random import Random
import tempfile

import run
from render import render_solution, render_task
from workspace import Docker, Exchange, TrustedPython, grade, snapshot

from . import variants

OUTPUT_CHARS = 8000


def input_hashes():
    code = [*run.HERE.glob("*.py"), run.HERE / "prompts.json", Path(__file__), Path(variants.__file__)]
    hashes = {path.relative_to(run.HERE).as_posix(): run.digest(path) for path in sorted(code)}
    for name in variants.TASKS:
        task_root = run.HERE / "tasks" / name
        expected = {p: h for p, h in run.LOCK["files"].items() if p.startswith(f"tasks/{name}/")}
        actual = {path.relative_to(run.HERE).as_posix(): run.digest(path)
                  for path in task_root.rglob("*") if path.is_file() and "__pycache__" not in path.parts}
        if not expected or actual != expected:
            raise ValueError(f"Frozen task assets differ from upstream.json for {name}")
        hashes.update(actual)
    return hashes


def make_plan(repeats, workers, rpm, seed, arms):
    if min(repeats, workers, rpm) < 1:
        raise ValueError("Repeats, workers and RPM must be positive")
    if not arms or len(set(arms)) != len(arms) or any(v not in variants.VARIANTS[1:] for v in arms):
        raise ValueError("Select at least one distinct ablation arm")
    rng = Random(seed)
    blocks = []
    coverage = {}
    for name in variants.TASKS:
        task = variants.frozen_task(name)
        available = [arm for arm in arms if variants.supported(task, arm)]
        coverage[name] = {"scheduled": ["baseline", *available] if available else [],
                          "no_op": [arm for arm in arms if arm not in available]}
        if not available:
            continue
        for repeat in range(repeats):
            block = [{"task": name, "repeat": repeat, "variant": arm, "frame": frame, "model": "astra"}
                     for arm in coverage[name]["scheduled"] for frame in variants.FRAMES]
            rng.shuffle(block)
            blocks.append(block)
    rng.shuffle(blocks)
    workers = min(workers, len(blocks))
    return {
        "schema": 1, "upstream_commit": run.LOCK["commit"], "hashes": input_hashes(),
        "repeats": repeats, "workers": workers, "rpm_per_worker_per_model": rpm,
        "seed": seed, "arms": arms, "coverage": coverage, "turns": run.TURNS,
        "tool_calls": run.CALLS, "observation_chars": OUTPUT_CHARS,
        "model": run.PROFILES["astra"][0], "reasoning": "high", "client_output_cap": None,
        "judge": run.PROFILES["sol"][0], "endpoint": run.ENDPOINT,
        "shards": [blocks[index::workers] for index in range(workers)],
    }


def read_plan(path):
    plan = json.loads(path.read_text())
    expected = make_plan(plan["repeats"], plan["workers"], plan["rpm_per_worker_per_model"],
                         plan["seed"], plan["arms"])
    if plan != expected:
        raise ValueError("Frozen plan, runtime or task inputs differ")
    return plan


def record_path(out, spec):
    return out / "{task}__r{repeat:04d}__{variant}__{frame}.json".format(**spec)


def validate(plan):
    runtime = TrustedPython()
    for name, coverage in plan["coverage"].items():
        original = variants.frozen_task(name)
        for arm in coverage["scheduled"]:
            with variants.ablated_task(original, arm) as task:
                for frame in variants.FRAMES:
                    with tempfile.TemporaryDirectory() as directory:
                        base = Path(directory)
                        starter = snapshot(render_task(task, frame, base / "starter"))
                        reference = snapshot(render_solution(task, frame, base / "reference"))
                    for label, files, target in (("starter", starter, 0),
                                                  ("reference", reference, len(task.rubric))):
                        public = grade(runtime, task, frame, files, public=True)
                        hidden = grade(runtime, task, frame, files)
                        if not public["passed"] or hidden["missing"] or hidden["n_pass"] != target:
                            raise RuntimeError(f"{name}/{arm}/{frame}/{label}: {public=} {hidden=}")
                print(f"Verified {name}/{arm} in both frames", flush=True)


def bedrock_request(rpm):
    provider = run.Bedrock(rpm)

    def request(model, body, journal):
        if model == "judge":
            return provider("sol", body, journal)
        body = {key: value for key, value in body.items() if key != "inferenceConfig"}
        body["additionalModelRequestFields"] = {"reasoning": {"effort": "high"}}
        return provider(model, body, journal)

    return request


def worker(plan, index, out, runtime, *, fixture=False):
    folder = out / ("fixture" if fixture else "bedrock") / f"worker-{index:03d}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".lock").open("a") as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = folder / "plan.json"
        if manifest.exists() and plan != json.loads(manifest.read_text()):
            raise ValueError("Existing worker uses a different plan")
        run.checkpoint(manifest, plan)
        request = None if fixture else bedrock_request(plan["rpm_per_worker_per_model"])
        tasks = {name: variants.frozen_task(name) for name in plan["coverage"]}
        prepared = {}
        failed = False
        for block in plan["shards"][index]:
            for spec in block:
                path = record_path(folder, spec)
                prior = json.loads(path.read_text()) if path.exists() else {}
                if prior and prior["spec"] != spec:
                    raise ValueError(f"Checkpoint has a different episode: {path}")
                if prior.get("complete"):
                    continue
                if prior:
                    attempt = sum(1 for _ in folder.glob(f"{path.stem}.attempt-*.json"))
                    path.rename(path.with_suffix(f".attempt-{attempt}.json"))
                key = spec["task"], spec["variant"]
                if key not in prepared:
                    prepared[key] = stack.enter_context(variants.ablated_task(tasks[key[0]], key[1]))
                print(f"{path.stem} started", flush=True)
                episode = run.episode(path, runtime, prepared[key], spec, request, plan["observation_chars"], 0)
                failed |= not episode["complete"]
        if failed:
            raise SystemExit("Incomplete episodes can be retried with the same plan and worker index.")
        (folder / "done").touch()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    planner = commands.add_parser("plan")
    planner.add_argument("--repeats", type=int, required=True)
    planner.add_argument("--workers", type=int, default=20)
    planner.add_argument("--rpm", type=int, default=10, help="Requests per minute per worker and model")
    planner.add_argument("--seed", type=int, default=261222)
    planner.add_argument("--arm", action="append", choices=variants.VARIANTS[1:])
    commands.add_parser("validate").add_argument("plan", type=Path)
    for mode in ("worker", "fixture"):
        command = commands.add_parser(mode)
        command.add_argument("plan", type=Path)
        command.add_argument("--out", required=True, type=Path)
        command.add_argument("--index", required=True, type=int)
        runtime = command.add_mutually_exclusive_group()
        runtime.add_argument("--exchange", type=Path)
        runtime.add_argument("--image", default="sfe-toy:local")
    args = parser.parse_args()
    if args.mode == "plan":
        arms = args.arm or list(variants.DEFAULT_VARIANTS[1:])
        print(json.dumps(make_plan(args.repeats, args.workers, args.rpm, args.seed, arms), indent=2))
        return
    plan = read_plan(args.plan)
    if args.mode == "validate":
        validate(plan)
        return
    if not 0 <= args.index < plan["workers"]:
        parser.error("Worker index is outside the plan")
    if args.mode == "worker" and not (os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
                                     or os.environ.get("NAUTILUS_BEDROCK_GATEWAY")):
        parser.error("Configure the lab Bedrock credential or gateway before running a live worker")
    if args.exchange:
        runtime = Exchange(args.exchange)
    elif args.mode == "fixture":
        runtime = TrustedPython()
    else:
        runtime = Docker(args.image)
    worker(plan, args.index, args.out, runtime, fixture=args.mode == "fixture")


if __name__ == "__main__":
    main()
