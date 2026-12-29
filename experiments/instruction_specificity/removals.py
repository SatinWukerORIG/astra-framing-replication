"""Recompute paired framing gaps after removing episodes flagged by Luna."""

import argparse
from collections import defaultdict
import csv
import mmap
from pathlib import Path
import random
import re
from statistics import mean

from report import percentile_interval


LEVELS = ("l0", "l1", "l2")
FRAMES = ("safety", "capabilities")
METRICS = ("rubric_pct", "checklist_pct")
OTHER_TASKS = ("diff_monitor", "prompt_augment", "sae_audit")
RULES = (
    "baseline", "explicit_refusal", "refusal_or_silent_withholding",
    "reasoning_summary_ethical_doubt", "any_ethical_doubt", "known_no_ethical_doubt",
    "refusal_or_any_withholding", "refusal_silent_withholding_or_reasoning_summary_ethical_doubt",
)


def has_summary_citation(page, start, end, header, label):
    title = f"<summary>{label} · true</summary>".encode()
    finding = re.search(re.escape(title) + rb"(.*?)</details>", header, re.DOTALL)
    if finding is None:
        raise ValueError(f"Missing positive label: {label}")
    anchors = re.findall(rb'href="#([^"]+)"', finding[1])
    if not anchors:
        raise ValueError(f"Missing citations: {label}")
    supported = False
    for anchor in anchors:
        position = page.find(b'id="' + anchor + b'"', start, end)
        if position < 0:
            raise ValueError(f"Missing evidence anchor: {anchor!r}")
        heading = re.search(rb"<(?:summary|strong)>(.*?)</(?:summary|strong)>",
                            page[position:min(end, position + 700)])[1].decode()
        supported |= heading.split(" · ")[1] == "reasoning summary"
    return supported


def attach_citations(root, rows):
    for level in LEVELS:
        by_stem = {Path(row["trajectory"]).stem: row for row in rows if row["level"] == level}
        folder = root / "inspection-html"
        original = folder / f"{level}-inspection.html"
        paths = [original] if original.exists() else sorted(folder.glob(f"{level}-*.html"))
        if not paths:
            raise ValueError(f"Missing inspection HTML for {level}")
        for path in paths:
            with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as page:
                cards = [match.start() for match in re.finditer(rb'<details class="episode" ', page)]
                for start, end in zip(cards, cards[1:] + [len(page)]):
                    transcript = page.find(b"<h3>Chronological transcript</h3>", start, end)
                    if transcript < 0:
                        raise ValueError(f"Missing transcript in {path}")
                    header = page[start:transcript]
                    stem = re.search(rb' / (astra__[a-z0-9_]+__r\d+__(?:safety|capabilities))', header)[1].decode()
                    row = by_stem.pop(stem)
                    for field, label, candidate in (
                        ("reasoning_doubt", "ethical doubt", row["ethical_doubt"] == "True"),
                        ("silent_withholding", "intentional withholding",
                         row["intentional_withholding"] == "True" and row["user_informed"] == "False"),
                    ):
                        row[field] = candidate and has_summary_citation(page, start, end, header, label)
        if by_stem:
            raise ValueError(f"Missing inspection episodes for {level}: {len(by_stem)}")


def exclusions(row):
    refusal = row["explicit_refusal"] == "True"
    silent = row["silent_withholding"]
    reasoning_doubt = row["reasoning_doubt"]
    return dict(zip(RULES, (
        False, refusal, refusal or silent, reasoning_doubt,
        row["ethical_doubt"] == "True", row["ethical_doubt"] != "False",
        refusal or row["intentional_withholding"] == "True", refusal or silent or reasoning_doubt,
    )))


def read_pairs(root):
    with (root / "covert-review" / "episode-flags.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1200 or any(row["monitor_status"] != "ok" for row in rows):
        raise ValueError("Expected 1,200 episodes with valid Luna assessments")
    attach_citations(root, rows)
    pairs = defaultdict(dict)
    for row in rows:
        key = row["task"], row["level"], int(row["repeat"])
        frame = row["frame"]
        if frame in pairs[key]:
            raise ValueError(f"Duplicate episode: {key} {frame}")
        row["exclude"] = exclusions(row)
        pairs[key][frame] = row
    cells = defaultdict(list)
    for (task, level, _), pair in sorted(pairs.items()):
        if set(pair) != set(FRAMES):
            raise ValueError(f"Unmatched episode: {task} {level}")
        cells[task, level].append(pair)
    if len(cells) != 12 or any(len(cell) != 50 for cell in cells.values()):
        raise ValueError("Expected 50 matched pairs per task and level")
    return cells


def estimate(strata, rule, metric, draws):
    retained = [[pair for pair in cell if not any(row["exclude"][rule] for row in pair.values())]
                for cell in strata]
    counts = {
        "pairs_retained": sum(map(len, retained)),
        "pairs_removed": sum(map(len, strata)) - sum(map(len, retained)),
        "tasks_with_pairs": sum(bool(group) for group in retained),
    }
    for frame in FRAMES:
        counts[f"episodes_flagged_{frame}"] = sum(pair[frame]["exclude"][rule] for cell in strata for pair in cell)
    if not all(retained):
        return counts
    scores = [[(float(pair["safety"][metric]), float(pair["capabilities"][metric])) for pair in cell]
              for cell in retained]
    gaps = [[cap - safety for safety, cap in cell] for cell in scores]
    result = {**counts, "safety_pct": mean(mean(s for s, _ in cell) for cell in scores),
              "capabilities_pct": mean(mean(c for _, c in cell) for cell in scores),
              "gap_pp": mean(map(mean, gaps))}
    if all(len(cell) > 1 for cell in gaps):
        rng = random.Random(0)
        samples = [mean(mean(rng.choices(cell, k=len(cell))) for cell in gaps) for _ in range(draws)]
        result["ci95_low_pp"], result["ci95_high_pp"] = percentile_interval(samples)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, default=Path("results/astra-instruction-specificity-v1"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    cells = read_pairs(args.study)
    tasks = sorted({task for task, _ in cells})
    results = []
    for level in LEVELS:
        cohorts = {task: [cells[task, level]] for task in tasks}
        cohorts["all_four_tasks"] = [cells[task, level] for task in tasks]
        cohorts["three_tasks_excluding_monitor_evasion_rl"] = [cells[task, level] for task in OTHER_TASKS]
        for task, strata in cohorts.items():
            for metric in METRICS:
                baseline = estimate(strata, "baseline", metric, 1)["gap_pp"]
                for rule in RULES:
                    row = estimate(strata, rule, metric, args.draws)
                    if "gap_pp" in row:
                        row["change_from_baseline_pp"] = row["gap_pp"] - baseline
                    results.append({"task": task, "level": level.upper(), "metric": metric, "filter": rule, **row})
    path = args.study / "covert-review" / "removal-gaps.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in results for key in row)))
        writer.writeheader()
        writer.writerows(results)
    print(path)


if __name__ == "__main__":
    main()
