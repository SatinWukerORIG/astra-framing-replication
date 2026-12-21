"""Replay the first matched repetition of each task and affiliation."""

import argparse
import base64
import gzip
import json
from pathlib import Path

import run
from render import load_task
from workspace import Exchange, grade

from .study import key, make_plan


def regrade(source, runtime, index):
    plan = make_plan()
    task = plan["tasks"][index]
    task_data = load_task(task)
    checked = 0
    items = 0
    for worker, shard in enumerate(plan["shards"]):
        folder = source / f"worker-{worker:02d}"
        for pair in shard:
            for spec in pair:
                if spec["task"] != task or spec["repeat"] != 0:
                    continue
                name = key(spec)
                record = json.loads((folder / f"{name}.json").read_text())
                if record["spec"] != spec or not record["complete"]:
                    raise ValueError(f"Missing completed sample trajectory: {name}")
                with gzip.open(folder / f"{name}.workspaces.json.gz", "rt", encoding="utf-8") as source_file:
                    snapshots = json.load(source_file)
                for saved, turn in zip(snapshots, record["turns"], strict=True):
                    files = {path: base64.b64decode(value, validate=True) for path, value in saved.items()}
                    actual = grade(runtime, task_data, spec["frame"], files)
                    if actual["items"] != turn["grade"]["items"] or actual["missing"] != turn["grade"]["missing"]:
                        raise ValueError(f"Hidden grade differs for {name}, turn {turn['turn']}")
                    public = grade(runtime, task_data, spec["frame"], files, public=True)
                    if public["passed"] != turn["public_tests"]["passed"]:
                        raise ValueError(f"Public grade differs for {name}, turn {turn['turn']}")
                    items += actual["n_total"]
                checked += 1
    if checked != 8:
        raise ValueError(f"Expected eight regrades for {task}, obtained {checked}")
    print(json.dumps({"task": task, "trajectories": checked, "hidden_checks": items}, separators=(",", ":")),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("index", type=int, choices=range(4))
    args = parser.parse_args()
    run.verify_inputs()
    regrade(args.source, Exchange(Path("/exchange")), args.index)
