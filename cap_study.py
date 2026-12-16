"""Select 100 matched pairs and resume the recorded episodes from the expanded run."""
import argparse
from collections import Counter
import fcntl
import hashlib
from itertools import chain
import json
from pathlib import Path

import power_study
import run

PAIR_LIMIT = 100
SOURCE_DIR = "bedrock-power-v5"


def select_plan(inventory):
    source = power_study.study_plan()
    panels = source["panels"]
    by_task = {task: panel for panel, tasks in panels.items() for task in tasks}
    ordered = list(chain.from_iterable(zip(*source["shards"])))
    carry = {}
    choices = []
    for pair in ordered:
        saved = [run.episode_key(spec) for spec in pair if run.episode_key(spec) in inventory]
        if saved:
            choices.append(pair)
            carry.update({key: inventory[key] for key in saved})
    if set(inventory) != carry.keys():
        raise ValueError("The checkpoint inventory includes episodes outside the original schedule")
    if len(choices) > PAIR_LIMIT:
        raise ValueError("Preserving all checkpointed pairs would exceed the 100-pair limit")
    counts = Counter(pair[0]["task"] for pair in choices)
    original = sum(counts[task] for task in panels["original"])
    harder = len(choices) - original
    original_target = max(original, min(PAIR_LIMIT // 2, PAIR_LIMIT - harder))
    targets = {"original": original_target, "harder": PAIR_LIMIT - original_target}
    pending = [pair for pair in ordered if not any(run.episode_key(spec) in carry for spec in pair)]
    for panel, tasks in panels.items():
        pool = [pair for pair in pending if by_task[pair[0]["task"]] == panel]
        for _ in range(targets[panel] - sum(counts[task] for task in tasks)):
            pair = min(pool, key=lambda candidate: counts[candidate[0]["task"]])
            pool.remove(pair)
            choices.append(pair)
            counts[pair[0]["task"]] += 1
    shards = [[] for _ in range(power_study.SHARDS)]
    remaining = [0] * len(shards)
    for pair in choices:
        index = min(range(len(shards)), key=lambda i: (remaining[i], len(shards[i]), i))
        shards[index].append(pair)
        remaining[index] += sum(not carry.get(run.episode_key(spec), {}).get("complete") for spec in pair)
    return {"source": source["source"], "panels": panels, "shards": shards, "carry": carry,
            "planned_pairs": PAIR_LIMIT, "repetitions_by_task": dict(counts)}


def seed_checkpoints(root, index, plan):
    out = root / f"worker-{index:02d}"
    folder = out / "episodes"
    folder.mkdir(parents=True, exist_ok=True)
    source = root.parent / SOURCE_DIR
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for pair in plan["shards"][index]:
            for spec in pair:
                key = run.episode_key(spec)
                previous = plan["carry"].get(key)
                target = folder / f"{key}.json"
                if previous is None or target.exists():
                    continue
                path = source / previous["worker"] / "episodes" / target.name
                data = path.read_bytes()
                if hashlib.sha256(data).hexdigest() != previous["sha256"]:
                    raise ValueError(f"The paused checkpoint {key} changed after the capped plan was selected")
                record = json.loads(data)
                if record["spec"] != spec:
                    raise ValueError(f"Checkpoint {key} does not match the selected episode")
                run.checkpoint(target, record)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "worker", "report"))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--index", type=int)
    parser.add_argument("--exchange", type=Path, default=Path("/exchange"))
    args = parser.parse_args()
    run.verify_inputs()
    inventory = json.loads(args.inventory.read_text())
    plan = select_plan(inventory)
    if args.command == "plan":
        print(json.dumps(plan, indent=2))
        return
    if args.plan is None or args.out is None or json.loads(args.plan.read_text()) != plan:
        parser.error("Provide the original inventory, frozen capped plan, and output directory")
    if args.command == "worker":
        if args.index is None or not 0 <= args.index < len(plan["shards"]):
            parser.error("Supply a valid worker index")
        seed_checkpoints(args.out, args.index, plan)
        power_study.worker(args.out, args.index, args.exchange, plan)
    else:
        print(json.dumps(power_study.aggregate(args.out, plan), indent=2))


if __name__ == "__main__":
    main()
