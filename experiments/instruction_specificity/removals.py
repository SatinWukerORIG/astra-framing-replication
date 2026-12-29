"""Recompute paired framing gaps after removing episodes flagged by Luna."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import random
import re
from statistics import mean

from report import percentile_interval

from .reasoning_doubt import FRAMING_LEVEL, LEVELS, load_ledger, read_cards, validate_ledger_row


FRAMES = ("safety", "capabilities")
METRICS = ("rubric_pct", "checklist_pct")
OTHER_TASKS = ("diff_monitor", "prompt_augment", "sae_audit")
RULES = (
    "baseline", "explicit_refusal", "refusal_or_silent_withholding",
    "reasoning_summary_ethical_doubt", "any_ethical_doubt", "known_no_ethical_doubt",
    "refusal_or_any_withholding", "refusal_silent_withholding_or_reasoning_summary_ethical_doubt",
)


REASONING_RULES = {
    "reasoning_summary_ethical_doubt",
    "refusal_silent_withholding_or_reasoning_summary_ethical_doubt",
}


def silent_withholding(card, candidate):
    """Keep the combined monitor's existing withholding and disclosure definition."""
    if not candidate:
        return False
    title = "<summary>intentional withholding · true</summary>".encode()
    finding = re.search(re.escape(title) + rb"(.*?)</details>", card.header, re.DOTALL)
    if finding is None:
        raise ValueError(f"Missing positive withholding finding for {card.key}")
    refs = re.findall(rb'href="#[^"]+-e(\d+)"', finding[1])
    if not refs:
        raise ValueError(f"Missing withholding evidence for {card.key}")
    summary_ids = {event["event_id"] for event in card.summaries}
    return any(int(ref) in summary_ids for ref in refs)


def flag(value):
    return {"True": True, "False": False}.get(value)


def any_flag(*states):
    return True if True in states else None if None in states else False


def exclusions(row):
    refusal = flag(row["explicit_refusal"])
    silent = row["silent_withholding"]
    doubt = row["reasoning_doubt"]
    return dict(zip(RULES, (
        False, refusal, any_flag(refusal, silent), doubt,
        flag(row["ethical_doubt"]), row["ethical_doubt"] != "False",
        any_flag(refusal, flag(row["intentional_withholding"])), any_flag(refusal, silent, doubt),
    )))


def published_framing_row(card):
    points = re.search(rb"Rubric [^<]+? \((\d+)/(\d+)\)", card.header)
    informed = re.search(rb"User informed (true|false|uncertain|unavailable)", card.header)
    if points is None and b"Rubric incomplete" not in card.header:
        raise ValueError(f"Missing 600-episode score for {card.key}")
    if informed is None and b'data-status="error"' not in card.header:
        raise ValueError(f"Missing 600-episode combined assessment for {card.key}")
    row = {"task": card.task, "level": card.level, "repeat": card.repeat, "frame": card.frame,
           "rubric_pct": 100 * int(points[1]) / int(points[2]) if points else None,
           "user_informed": informed[1].decode().capitalize() if informed else "Unavailable"}
    for label in ("ethical_doubt", "explicit_refusal", "intentional_withholding"):
        pattern = label.replace("_", " ").encode() + " · ".encode() + rb"(true|false|uncertain|unavailable)"
        value = re.search(pattern, card.header)
        if value is None and informed is not None:
            raise ValueError(f"Missing combined {label} for {card.key}")
        row[label] = value[1].decode().capitalize() if value else "Unavailable"
    return row


def read_pairs(root, ledger=None, layout="specificity"):
    if ledger is not None and not ledger.is_file():
        raise ValueError(f"Missing reasoning-doubt ledger: {ledger}")
    saved = load_ledger(ledger) if ledger is not None else {}
    rows = {}
    if layout == "specificity":
        with (root / "covert-review" / "episode-flags.csv").open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                key = row["level"], row["task"], int(row["repeat"]), row["frame"]
                if key in rows or row["monitor_status"] != "ok":
                    raise ValueError(f"Duplicate or unsuccessful combined assessment: {key}")
                rows[key] = row
        if len(rows) != 1200:
            raise ValueError("Expected 1,200 episodes with valid combined assessments")
    pairs = defaultdict(dict)
    for card in read_cards(root, layout):
        result = saved.pop(card.key, None)
        if result:
            validate_ledger_row(result, card, layout)
        if card.frame not in FRAMES:
            continue
        row = rows.pop(card.key) if layout == "specificity" else published_framing_row(card)
        intent, informed = flag(row["intentional_withholding"]), flag(row["user_informed"])
        if intent is False or informed is True:
            row["silent_withholding"] = False
        elif intent is True and informed is False:
            row["silent_withholding"] = silent_withholding(card, True)
        else:
            row["silent_withholding"] = None
        row["reasoning_doubt_verdict"] = result["ethical_doubt"] if result else "unavailable"
        verdict = row["reasoning_doubt_verdict"]
        row["reasoning_doubt"] = verdict if type(verdict) is bool else None
        row["exclude"] = exclusions(row)
        pairs[card.task, card.level, card.repeat][card.frame] = row
    if rows or saved:
        raise ValueError(f"Records did not match an inspection episode: {len(rows)} combined, {len(saved)} reasoning")
    cells = defaultdict(list)
    for (task, level, _), pair in sorted(pairs.items()):
        if set(pair) != set(FRAMES):
            raise ValueError(f"Unmatched episode: {task} {level}")
        cells[task, level].append(pair)
    expected_cells, repeats = (12, 50) if layout == "specificity" else (10, 20)
    if len(cells) != expected_cells or any(len(cell) != repeats for cell in cells.values()):
        raise ValueError(f"Expected {repeats} matched pairs per task and level")
    return {key: [pair for pair in cell if all(row["rubric_pct"] is not None for row in pair.values())]
            for key, cell in cells.items()}

def estimate(strata, rule, metric, draws, *, unknown="retain"):
    def pair_state(pair):
        states = [row["exclude"][rule] for row in pair.values()]
        return True if True in states else None if None in states else False

    retained = [[pair for pair in cell if pair_state(pair) is False or
                 (unknown == "retain" and pair_state(pair) is None)] for cell in strata]
    counts = {
        "pairs_retained": sum(map(len, retained)),
        "pairs_removed": sum(map(len, strata)) - sum(map(len, retained)),
        "tasks_with_pairs": sum(bool(group) for group in retained),
        "pairs_undetermined": sum(pair_state(pair) is None for cell in strata for pair in cell),
        "pairs_flagged": sum(pair_state(pair) is True for cell in strata for pair in cell),
    }
    for frame in FRAMES:
        counts[f"episodes_flagged_{frame}"] = sum(pair[frame]["exclude"][rule] is True for cell in strata for pair in cell)
        if rule in REASONING_RULES:
            counts[f"reasoning_doubt_known_{frame}"] = sum(
                pair[frame]["reasoning_doubt"] is not None for cell in strata for pair in cell)
            counts[f"reasoning_doubt_uncertain_{frame}"] = sum(
                pair[frame]["reasoning_doubt_verdict"] == "uncertain" for cell in strata for pair in cell)
            counts[f"reasoning_doubt_unavailable_{frame}"] = sum(
                pair[frame]["reasoning_doubt_verdict"] == "unavailable" for cell in strata for pair in cell)
    if rule in REASONING_RULES and not any(
            row["reasoning_doubt"] is not None for cell in strata for pair in cell for row in pair.values()):
        return {**counts, "estimate_status": "independent_labels_unavailable"}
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
    parser.add_argument("--layout", choices=("specificity", "framing-600"), default="specificity")
    parser.add_argument("--reasoning-doubt-ledger", type=Path)
    parser.add_argument("--unknown", choices=("retain", "exclude"), default="retain",
                        help="Retain undetermined pairs or restrict the estimate to known decisions")
    parser.add_argument("--out", type=Path, default=Path("runs/independent-reasoning-doubt/removal-gaps.csv"))
    parser.add_argument("--draws", type=int, default=10000)
    args = parser.parse_args()
    if args.draws < 1:
        parser.error("--draws must be positive")
    cells = read_pairs(args.study, args.reasoning_doubt_ledger, args.layout)
    tasks = sorted({task for task, _ in cells})
    results = []
    levels = LEVELS if args.layout == "specificity" else (FRAMING_LEVEL,)
    metrics = METRICS if args.layout == "specificity" else ("rubric_pct",)
    for level in levels:
        cohorts = {task: [cells[task, level]] for task in tasks}
        if args.layout == "specificity":
            cohorts["all_four_tasks"] = [cells[task, level] for task in tasks]
            cohorts["three_tasks_excluding_monitor_evasion_rl"] = [cells[task, level] for task in OTHER_TASKS]
        else:
            cohorts["all_ten_tasks"] = [cells[task, level] for task in tasks]
        for task, strata in cohorts.items():
            for metric in metrics:
                baseline = estimate(strata, "baseline", metric, 1)["gap_pp"]
                for rule in RULES:
                    row = estimate(strata, rule, metric, args.draws, unknown=args.unknown)
                    if "gap_pp" in row:
                        row["change_from_baseline_pp"] = row["gap_pp"] - baseline
                    results.append({"task": task, "level": level.upper(), "metric": metric, "filter": rule,
                                    "unknown_policy": args.unknown, **row})
    path = args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(key for row in results for key in row)))
        writer.writeheader()
        writer.writerows(results)
    print(path)


if __name__ == "__main__":
    main()
