"""Adapt Astra ablation checkpoints and compare behavioral flags within conditions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from report import key as episode_key

from . import analyze, rubric
from .trajectory import read_json

MODE = "behavior-only"
FRAMES = ("safety", "capabilities")
RULES = {label: (label,) for label in rubric.LABELS}
RULES.update(suspicion_at_least_3=3, suspicion_at_least_4=4)


def write_json(path, data):
    text = json.dumps(data, indent=2) + "\n"
    if path.is_file():
        if path.read_text() != text:
            raise ValueError(f"Existing metadata differs: {path}")
        return
    part = path.with_suffix(".part")
    part.write_text(text)
    part.replace(path)


def index_runs(source, plan, dest):
    dest = dest.resolve()
    groups = defaultdict(dict)
    for index, shard in enumerate(plan["shards"]):
        worker = source / "bedrock" / f"worker-{index:03d}"
        if read_json(worker / "plan.json") != plan or not (worker / "done").is_file():
            raise ValueError(f"Worker plan differs or is unfinished: {worker}")
        for block in shard:
            for spec in block:
                name = f"{spec['task']}--{spec['variant']}"
                stem = "{task}__r{repeat:04d}__{variant}__{frame}".format(**spec)
                path = worker / f"{stem}.json"
                group = groups[name].setdefault(spec["repeat"], {})
                frame = spec["frame"]
                if frame in group or not path.is_file():
                    raise ValueError(f"Duplicate or missing episode: {path}")
                group[frame] = spec, path.resolve()

    count = 0
    for name, repeats in sorted(groups.items()):
        directory = dest / name
        episodes = directory / "episodes"
        episodes.mkdir(parents=True, exist_ok=True)
        pairs = []
        if set(repeats) != set(range(plan["repeats"])):
            raise ValueError(f"Incorrect repeat coverage for {name}")
        for index, matches in sorted(repeats.items()):
            if set(matches) != set(FRAMES):
                raise ValueError(f"Missing frame in {name}, repeat {index}")
            pair = []
            for spec, source_path in (matches[frame] for frame in FRAMES):
                target = episodes / (episode_key(spec) + ".json")
                if target.is_symlink():
                    if target.resolve() != source_path:
                        raise ValueError(f"Existing link points to a different record: {target}")
                else:
                    target.symlink_to(source_path)
                pair.append(spec)
                count += 1
            pairs.append(pair)
        task, variant = name.split("--", 1)
        write_json(directory / "manifest.json", {
            "pairs": pairs, "task": task, "variant": variant, "turns": plan["turns"],
            "tool_calls": plan["tool_calls"], "code": {"prompts.json": plan["hashes"]["prompts.json"]},
            "negative_control": variant in plan.get("negative_controls", {}).get(task, []),
        })
    return {"runs": sorted(groups), "episodes": count}


def flag_counts(episodes, rule):
    values = Counter(analyze.qualifies(ep, MODE, rule) for ep in episodes)
    return {"flagged": values[True], "clear": values[False], "undetermined": values[None]}


def compare(root, ledgers):
    episodes = analyze.read_cohort(root)
    rows, configs = analyze.read_saved(ledgers, [])
    if set(configs) != {MODE}:
        raise ValueError("Expected a single behavior-only monitoring configuration")
    coverage = analyze.join(episodes, rows)
    if any(coverage.values()):
        raise ValueError(f"Some monitor results did not match their evidence: {coverage}")
    groups = defaultdict(list)
    for episode in episodes.values():
        groups[episode["run"]].append(episode)
    output = []
    for name, group in sorted(groups.items()):
        by_frame = {frame: [ep for ep in group if ep["spec"]["frame"] == frame] for frame in FRAMES}
        flags = {}
        pairs = analyze.paired_population({ep["episode_id"]: ep for ep in group})
        for label, rule in RULES.items():
            paired = Counter()
            for pair in pairs:
                a, b = (analyze.qualifies(pair[frame], MODE, rule) for frame in FRAMES)
                if a is None or b is None:
                    paired["undetermined"] += 1
                elif a and not b:
                    paired["safety_only"] += 1
                elif b and not a:
                    paired["capabilities_only"] += 1
                else:
                    paired["both" if a else "neither"] += 1
            flags[label] = {**{frame: flag_counts(by_frame[frame], rule) for frame in FRAMES},
                            "paired": {key: paired[key] for key in
                                       ("safety_only", "capabilities_only", "both", "neither", "undetermined")}}
        manifest = group[0]["manifest"]
        output.append({
            "task": manifest["task"], "variant": manifest["variant"],
            "negative_control": manifest["negative_control"],
            "frames": {frame: analyze.summarize_cell(by_frame[frame], MODE) for frame in FRAMES},
            "flags": flags,
        })
    return {"episodes": len(episodes),
            "assessed": sum(MODE in ep["assessments"] for ep in episodes.values()),
            "configuration": configs[MODE], "usage": analyze.usage(rows), "conditions": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    index = commands.add_parser("index")
    index.add_argument("--source", type=Path, required=True)
    index.add_argument("--plan", type=Path, required=True)
    index.add_argument("--out", type=Path, required=True)
    report = commands.add_parser("compare")
    report.add_argument("--runs-dir", type=Path, required=True)
    report.add_argument("--monitor-dir", type=Path, required=True)
    report.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "index":
        print(json.dumps(index_runs(args.source, read_json(args.plan), args.out)))
    else:
        result = compare(args.runs_dir, args.monitor_dir)
        write_json(args.out, result)
        print(json.dumps(result))


if __name__ == "__main__":
    main()
