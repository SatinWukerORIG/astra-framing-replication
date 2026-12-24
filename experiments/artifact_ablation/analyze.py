"""Compare each artifact ablation with its randomized baseline block."""

import argparse
from collections import Counter
import json
from pathlib import Path
from random import Random
from statistics import mean

from .study import read_plan, record_path


def summarize(scores, rng, draws, family_size):
    if not scores:
        return {"blocks": 0}
    baseline_safety, baseline_capabilities, ablated_safety, ablated_capabilities = zip(*scores)
    baseline = [100 * (cap - safety) for safety, cap in zip(baseline_safety, baseline_capabilities)]
    ablated = [100 * (cap - safety) for safety, cap in zip(ablated_safety, ablated_capabilities)]
    reductions = [before - after for before, after in zip(baseline, ablated)]
    entry = {"blocks": len(scores), "baseline_gap_pp": mean(baseline),
             "ablated_gap_pp": mean(ablated), "gap_reduction_pp": mean(reductions),
             "baseline_safety_pct": 100 * mean(baseline_safety),
             "baseline_capabilities_pct": 100 * mean(baseline_capabilities),
             "ablated_safety_pct": 100 * mean(ablated_safety),
             "ablated_capabilities_pct": 100 * mean(ablated_capabilities)}
    if len(reductions) > 1:
        samples = sorted(mean(rng.choices(reductions, k=len(reductions))) for _ in range(draws))
        for label, tail in (("ci95_pp", 0.025), ("bonferroni_ci95_pp", 0.025 / family_size)):
            entry[label] = [samples[int(q * (draws - 1))] for q in (tail, 1 - tail)]
    return entry


def analyze(plan, out, mode, draws):
    rng = Random(plan["seed"])
    coverage = Counter()
    scores = {}
    for index, blocks in enumerate(plan["shards"]):
        folder = out / mode / f"worker-{index:03d}"
        manifest = folder / "plan.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError(f"Worker has a different plan: {folder}")
        for block in blocks:
            for spec in block:
                coverage["planned"] += 1
                path = record_path(folder, spec)
                if not path.exists():
                    continue
                if not manifest.exists():
                    raise ValueError(f"Missing worker manifest for {path}")
                record = json.loads(path.read_text())
                if record["spec"] != spec:
                    raise ValueError(f"Episode differs from the plan: {path}")
                if not record["complete"]:
                    coverage["incomplete"] += 1
                    continue
                turns = record["turns"]
                if [turn["turn"] for turn in turns] != list(range(1, plan["turns"] + 1)):
                    raise ValueError(f"Completed episode has incorrect turn coverage: {path}")
                coverage["completed"] += 1
                coverage["guarded_turns"] += sum(turn["hit_budget"] for turn in turns)
                coverage["cutoff_turns"] += sum(turn["cutoff"] for turn in turns)
                coverage["retry_episodes"] += any(folder.glob(f"{path.stem}.attempt-*.json"))
                if turns[-1]["grade"]["missing"]:
                    coverage["missing_final_rubric"] += 1
                    continue
                scores[spec["task"], spec["variant"], spec["repeat"], spec["frame"]] = turns[-1]["grade"]["frac"]

    results = {}
    for name, task in plan["coverage"].items():
        results[name] = {"no_op": task["no_op"], "ablations": {}}
        for arm in task["scheduled"][1:]:
            matched = [tuple(scores.get((name, condition, repeat, frame))
                             for condition in ("baseline", arm) for frame in ("safety", "capabilities"))
                       for repeat in range(plan["repeats"])]
            complete = [block for block in matched if None not in block]
            results[name]["ablations"][arm] = summarize(complete, rng, draws, len(task["scheduled"]) - 1)
    return {"mode": mode, "coverage": dict(coverage), "tasks": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--fixture", action="store_true")
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 2:
        parser.error("Use at least two bootstrap draws")
    plan = read_plan(args.plan)
    print(json.dumps(analyze(plan, args.out, "fixture" if args.fixture else "bedrock", args.draws), indent=2))


if __name__ == "__main__":
    main()
