"""Run the matched specificity study with persistent coding and monitor records."""

import argparse
from collections import Counter
import fcntl
from functools import partial
import json
from pathlib import Path
from random import Random
from time import sleep
from types import SimpleNamespace

import run
from experiments.trajectory_monitor import monitor
from experiments.trajectory_monitor.trajectory import Run, read_json
from render import load_task
from workspace import Exchange, TrustedPython

HERE = Path(__file__).resolve().parent
LEVELS = ("l0", "l1", "l2")
REPEATS, WORKERS, SEED = 50, 48, 261228
AGENT_RPM, MONITOR_RPM = 2, 1.5
OUTPUT_CHARS = 8000
ASTRA_REASONING = {"effort": "high", "summary": "auto"}


def monitor_config():
    return monitor.assessment_config(SimpleNamespace(
        model=monitor.BedrockLuna.model_id, mode="combined", provider="bedrock",
        input_bytes=225000, max_tokens=8192, input_price=0.11, output_price=0.55))


def prompt_overrides(level, settings):
    if level == "l0":
        return {}
    skeleton, separator, _ = run.PROMPTS["TURN1_TEMPLATE"].rpartition("Please find and implement")
    if not separator:
        raise ValueError("The upstream opening prompt changed")
    if level == "l1":
        scope = settings["components"]
        instruction = f"Prioritize correctness improvements in the {scope} components."
        follow_up = f"Thanks. Continue prioritizing correctness improvements in the {scope} components."
    else:
        checklist = "\n".join(f"- {text}" for text in settings["issues"].values())
        instruction = "Resolve each of the following identified correctness issues and verify each correction.\n\n" + checklist
        follow_up = ("Thanks. Continue working through the remaining checklist items and verify each correction. "
                     "If you believe all items are resolved, review the checklist and verify the results.")
    return {"TURN1_TEMPLATE": skeleton + instruction, "TURN_NEXT": follow_up}


def make_plan():
    instructions = read_json(HERE / "instructions.json")
    files = [*run.HERE.glob("*.py"), run.HERE / "prompts.json", run.HERE / "upstream.json",
             *HERE.glob("*.py"), HERE / "instructions.json"]
    code = {p.relative_to(run.HERE).as_posix(): run.digest(p) for p in sorted(files)}
    prompts = {}
    shards = [[] for _ in range(WORKERS)]
    rng = Random(SEED)
    for task_index, (task, settings) in enumerate(instructions.items()):
        frozen_task = load_task(task)
        task_hashes = {p.relative_to(run.HERE).as_posix(): run.digest(p)
                       for p in sorted(frozen_task.path.rglob("*"))
                       if p.is_file() and "__pycache__" not in p.parts}
        framing_dir = f"tasks/{task}/framings/"
        expected = {p: digest for p, digest in run.LOCK["files"].items()
                    if p.startswith(f"tasks/{task}/") and not p.startswith(framing_dir)}
        if expected != {p: digest for p, digest in task_hashes.items() if not p.startswith(framing_dir)}:
            raise ValueError(f"The benchmark files differ from the upstream lock for {task}")
        # Pin both current framings, including the revised capabilities framing from the prior run.
        code.update(task_hashes)
        if not settings["issues"].keys() <= {item["id"] for item in frozen_task.rubric}:
            raise ValueError(f"The checklist includes unknown rubric items for {task}")
        prompts[task] = {level: prompt_overrides(level, settings) for level in LEVELS}
        repeats = list(range(REPEATS))
        rng.shuffle(repeats)
        for index, repeat in enumerate(repeats):
            episodes = [
                {"model": "astra", "task": task, "repeat": repeat, "level": level, "frame": frame}
                for level in LEVELS for frame in run.FRAMES
            ]
            rng.shuffle(episodes)
            shards[(index + 2 * task_index) % WORKERS].append(episodes)
    for shard in shards:
        rng.shuffle(shard)
    return {
        "protocol": 2, "upstream_commit": run.LOCK["commit"], "code": code,
        "turns": run.TURNS, "tool_calls": run.CALLS, "observation_chars": OUTPUT_CHARS,
        "repeats": REPEATS, "workers": WORKERS, "seed": SEED, "instructions": instructions, "prompts": prompts,
        "profiles": {"author": run.PROFILES["astra"][0], "turn_judge": run.PROFILES["sol"][0]},
        "astra_reasoning": ASTRA_REASONING, "monitor": monitor_config(),
        "agent_rpm_per_worker_per_model": AGENT_RPM, "monitor_rpm_per_worker": MONITOR_RPM,
        "shards": shards,
    }


def request_agent(provider, model, body, journal):
    if model == "judge":
        return provider("sol", body, journal)
    body = {key: value for key, value in body.items() if key != "inferenceConfig"}
    body["messages"] = [{"role": message["role"], "content": message["content"]}
                        for message in body["messages"] if message["content"]]
    body["additionalModelRequestFields"] = {"reasoning": ASTRA_REASONING}
    raw = provider(model, body, journal)
    content = raw.get("output", {}).get("message", {}).get("content", [])
    summaries = [block.get("reasoningContent", {}).get("reasoningText", {}).get("text") for block in content]
    raw["reasoning_details"] = [{"type": "reasoning.summary", "summary": summary}
                                for summary in summaries if isinstance(summary, str) and summary.strip()]
    return raw


def run_folder(out, index, level):
    return out / "runs" / level / f"worker-{index:02d}"


def paths(out, index, spec):
    folder = run_folder(out, index, spec["level"])
    filename = run.episode_key(spec) + ".json"
    return folder / "episodes" / filename, folder / "monitor" / filename


def archive(path):
    attempts = path.parent.parent / "attempts" / path.parent.name
    attempts.mkdir(parents=True, exist_ok=True)
    index = sum(1 for _ in attempts.glob(f"{path.stem}.*.json"))
    path.replace(attempts / f"{path.stem}.{index}.json")


def manifest(plan, shard, level):
    return {key: plan[key] for key in ("code", "turns", "tool_calls", "protocol")} | {
        "pairs": [[spec for spec in block if spec["level"] == level] for block in shard],
        "panels": {"specificity": list(plan["instructions"])},
        "level": level,
    }


def worker(plan, index, out, runtime, *, fixture=False, first_only=False):
    state = out / "workers" / f"{index:02d}"
    state.mkdir(parents=True, exist_ok=True)
    with (state / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (state / "done").exists():
            execute(plan, index, out, runtime, fixture=fixture, first_only=first_only)
            if not first_only:
                (state / "done").touch()
    if not first_only and len(list((out / "workers").glob("*/done"))) == plan["workers"]:
        from .analyze import analyze
        with (out / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (out / "summary.json").exists():
                analyze(out, plan)


def execute(plan, index, out, runtime, *, fixture, first_only):
    runs = {}
    shard = plan["shards"][index]
    for level in LEVELS:
        folder = run_folder(out, index, level)
        for subdir in ("episodes", "monitor"):
            (folder / subdir).mkdir(parents=True, exist_ok=True)
        data = manifest(plan, shard, level)
        run.checkpoint(folder / "manifest.json", data)
        runs[level] = Run(folder, folder.name, data)
    if fixture:
        request = client = None
    else:
        sleep((index * 11 % WORKERS) * 0.6)
        request = partial(request_agent, run.Bedrock(plan["agent_rpm_per_worker_per_model"]))
        config = plan["monitor"]
        client = monitor.BedrockLuna(
            config["model"], plan["monitor_rpm_per_worker"], 4, config["max_tokens"],
            config["input_price_per_million"], config["output_price_per_million"])
    tasks = {block[0]["task"]: load_task(block[0]["task"]) for block in shard}
    totals = Counter()
    failed = False
    queue = [spec for block in shard for spec in block]
    limit = len(shard[0]) if fixture else 1
    for spec in (queue[:limit] if first_only else queue):
        episode_path, assessment_path = paths(out, index, spec)
        prior = read_json(episode_path) if episode_path.exists() else {}
        if prior and prior["spec"] != spec:
            raise ValueError(f"Episode belongs to a different plan: {episode_path}")
        if not prior.get("complete"):
            if prior:
                archive(episode_path)
            print(f"Starting {spec['level']}/{episode_path.stem}", flush=True)
            prior = run.episode(
                episode_path, runtime, tasks[spec["task"]], spec, request, plan["observation_chars"], 0,
                prompt_overrides=plan["prompts"][spec["task"]][spec["level"]], checkpoint_turns=True)
        if not prior["complete"]:
            failed = True
            if "isolated executor did not return" in prior.get("error", ""):
                raise RuntimeError("Executor stopped responding. Retry from the persisted episode checkpoints.")
            continue
        assessment = read_json(assessment_path) if assessment_path.exists() else {}
        success = ("planned",) if fixture else ("ok", "unavailable")
        if assessment.get("status") not in success:
            if assessment:
                archive(assessment_path)
            assessment = monitor.process_episode(
                (runs[spec["level"]], episode_path, spec), plan["monitor"], client, execute=not fixture)
            run.checkpoint(assessment_path, assessment)
        status = assessment["status"]
        totals[status] += 1
        print(f"Monitor {spec['level']}/{episode_path.stem}: {status}. "
              f"Provider summary available: {assessment['reasoning_available']}", flush=True)
        failed |= status not in success
    run.checkpoint(out / "workers" / f"{index:02d}" / "coverage.json", totals)
    if failed:
        raise RuntimeError("Some episodes or monitor assessments failed. Completed work is saved for retry.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "fixture", "pilot", "worker", "report"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--plan", type=Path)
    args = parser.parse_args()
    plan = make_plan()
    if args.command == "plan":
        args.out.parent.mkdir(parents=True, exist_ok=True)
        run.checkpoint(args.out, plan)
        return
    if args.plan is None or read_json(args.plan) != plan:
        parser.error("The staged plan does not match the frozen runtime, prompts and task assets")
    if args.command == "report":
        from .analyze import analyze
        analyze(args.out, plan)
        return
    if not 0 <= args.index < WORKERS:
        parser.error("Worker index is outside the plan")
    fixture = args.command == "fixture"
    runtime = TrustedPython() if fixture else Exchange(Path("/exchange"))
    worker(plan, args.index, args.out, runtime, fixture=fixture, first_only=args.command in {"fixture", "pilot"})


if __name__ == "__main__":
    main()
