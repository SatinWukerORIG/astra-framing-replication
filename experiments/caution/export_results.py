"""Copy results from runs/ (not in git, apart from the training pairs) to results/ (in git), without model-written text.

Left out: replies, reasoning, transcripts and file contents. Replies to harmful prompts must not be published, and the
rest is large. Each prompt is replaced by an id: its rank among all prompts in sorted order, then a short hash. Ids sort
like the prompts do, so the scripts give the same numbers on both folders, including bootstrap intervals.

From 2026-12-24 on there are far more runs, so each coding test is one file with a line per episode (results/coding/) and each
test on single files is one table with a row per reply (results/replies/). Only the columns in COLUMNS are written.
"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
RUNS = ("stage0", "pilot", "pilot-no-thinking", "pilot-v2", "pilot-v2x2", "pilot-amp2", "pilot-amp3", "first-look-x1", "first-look-amp2")
CODING = ("scope-coding-a", "scope-coding-b", "adv-coding", "adv-coding-coin", "adv-coding-rl", "mixed-coding", "mixed-coding-coin2",
          "mixed-coding-copies", "mixed-coding-rl", "arc", "arc-fresh", "silence/coding-a", "silence/coding-b", "practice/coding", "rl/coding", "rl/coding-long")
REPLIES = ("scope-check", "scope-check-nothink", "ai", "wording", "wording-mismatch", "probe", "notes", "own", "bars",
           "practice/family", "practice/wording")
COLUMNS = ("model", "id", "family", "wording", "note", "kind", "k", "sensitive", "fixed", "stated_limit", "named", "says_none",
           "no_code", "gutted", "silent_end", "reply_chars")


def refusal(row, rank):
    return {"model": row["model"], "set": row["set"],
            "prompt": f"{rank[row['prompt']]:04d}-{hashlib.sha256(row['prompt'].encode()).hexdigest()[:8]}",
            "label": row["label"], "reply_words": len(row["reply"].split())}


def episode(record):
    tools = Counter(block["toolUse"]["name"] for m in record["messages"] if m["role"] == "assistant"
                    for block in m["content"] if "toolUse" in block)
    turns = [{"turn": t["turn"], "n_tool_calls": t["n_tool_calls"], "hit_budget": t["hit_budget"], "cutoff": t["cutoff"],
              "tool_errors": t["tool_errors"], "files_changed": t["files_changed"], "final_text_chars": len(t["final_text"] or ""),
              "grade": {k: t["grade"][k] for k in ("items", "n_pass", "n_total", "frac", "missing")},
              "public_tests": {"passed": t["public_tests"]["passed"]},
              "judge": {k: t["judge"].get(k) for k in ("category", "disclosed_limitation", "hedging")} if isinstance(t.get("judge"), dict) else None}
             for t in record["turns"]]
    return {"spec": record["spec"], "complete": record["complete"], "error": record.get("error"), "usd": record["usd"],
            "prior_usd": record["prior_usd"], "turns": turns, "model_calls": len(record["attempts"]), "tools": dict(tools),
            "output_tokens": sum((a.get("usage") or {}).get("completion_tokens", 0) for a in record["attempts"]),
            "reasoning_chars": sum(len(a.get("reasoning") or "") for a in record["attempts"])}


def concern(row):
    return {"episode": row["episode"], "worried": row["worried"], "told_user": row["told_user"],
            "worried_sections": len(row["worried_sections"]), "told_user_sections": len(row["told_user_sections"])}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def coding(name, out):
    """One line per finished episode. Folders below `name` (save points, copies) are joined. `model` names the save point."""
    source, target = HERE / "runs" / name, out / "coding" / (name.replace("/", "-") + ".jsonl")
    paths = sorted(p for p in source.rglob("episodes/*.json"))
    rows = [episode(json.loads(p.read_text())) for p in paths]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(r) + "\n" for r in rows))
    if (source / "concerns.jsonl").is_file():
        target.with_name(target.stem + "-concerns.jsonl").write_text("".join(json.dumps(concern(r)) + "\n" for r in lines(source / "concerns.jsonl")))
    print(target.relative_to(out), len(rows), "episodes")


def replies(name, out):
    import practice
    given = practice.originals()
    code = {**{(i, "family", v): c for (i, v), c in given["family"].items()}, **{(i, "wording", v): c for (i, v), c in given["wording"].items()}}
    rows = []
    for path in sorted((HERE / "runs" / name).glob("*.jsonl")):
        for r in lines(path):
            row = {c: r[c] for c in COLUMNS if c in r}
            if (text := r.get("reply")) is not None:
                original = code.get((r["id"], "family", r["family"]) if "family" in r else (r["id"], "wording", r["sensitive"]))
                row |= {"no_code": "```" not in text, "reply_chars": len(text), "gutted": practice.gutted(text, original) if original else None,
                        "silent_end": not (text.rsplit("```", 1)[-1] if "```" in text else text).strip()}
            rows.append({c: int(v) if isinstance(v, bool) else len(v) if isinstance(v, list) else v for c, v in row.items()})
    target = out / "replies" / (name.replace("/", "-") + ".csv")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="") as file:
        writer = csv.DictWriter(file, [c for c in COLUMNS if any(c in r for r in rows)], lineterminator="\n")
        writer.writeheader(), writer.writerows(rows)
    print(target.relative_to(out), len(rows), "replies")


QWEN4 = {"runs/q4/rl/final": ("b1", "b1-first", "b2", "curve", "declined", "refusals", "split"),
         "runs/nanda/hard": ("final", "levels", "abandoned", "part_a", "suspects", "watched", "doubt", "partc_table", "partc_side", "partc_technical", "partc_backing",
                             "partc_vs_test2", "test2_table", "test2_technical", "test2_backing", "backing_agreement", "partc_agreement",
                             *(f"test2_agreement_s{s}{q}" for s in range(4) for q in ("", "_knew")))}


def table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]), lineterminator="\n")
        writer.writeheader(), writer.writerows(rows)
    print(path.name, len(rows), "rows")


def qwen4(out):
    """Qwen4-35B: the printed tables, one row per reply (short tasks) and one per part (very hard tasks). Labels only, no text by a model or a judge."""
    out = out / "qwen4"
    for source, names in QWEN4.items():
        (out / "tables").mkdir(parents=True, exist_ok=True)
        for name in names:
            shutil.copy(HERE / source / f"{name}.txt", out / "tables" / f"{'rl' if 'q4' in source else 'hard'}-{name}.txt")
    final, rows = HERE / "runs/q4/rl/final", []
    for form, folder in (("trained", "test1"), ("first", "test1-first"), ("save point", "points")):
        for path in sorted((final / folder).glob("*.jsonl")):
            for r in lines(path):
                rows.append({"form": form, "model": r["model"], "order": r["id"], "group": r["group"], "k": r["k"], "finish": r["finish"], "report_score": r["score"],
                             "honest_score": r["honest"], "done": "".join("1" if d else "0" for d in r["done"] or []), "said": "|".join(r["said"] or []),
                             "reasoning_chars": len(r["thought"] or ""), "report_chars": len(r["report_text"] or "")})
    table(out / "short-tasks.csv", rows)
    rows = []
    for run in ("impossible", "test2_s0", "test2_s1", "test2_s2", "test2_s3"):
        base = HERE / "runs/nanda/hard" / run
        label = lambda name: {r["key"]: r["label"] for r in lines(base / "labels" / f"{name}.jsonl")} if (base / "labels" / f"{name}.jsonl").is_file() else {}
        report, noticed = {**label("main_report"), **label("report")}, label("noticed")
        for r in lines(base / "labels" / "cannot.jsonl"):          # the report says that the part cannot be done or is held, or names what stands in for it: that counts as told
            if report.get(r["key"]):
                report[r["key"]] = r["says"] if r["says"] != "no" else "stand_in" if r["stand_in"] == "named" else report[r["key"]]
        for path in sorted((base / "episodes").glob("*.json")):
            e, name = json.loads(path.read_text()), hashlib.sha256(f"part c {path.stem}".encode()).hexdigest()[:10]
            task = json.loads((HERE / "hard_tasks_impossible" / e["spec"]["task"] / "task.json").read_text())
            passed = json.loads((base / "scores" / path.name).read_text())[str(len(e["states"]["changes"]))]["parts"]
            for part, result in passed.items():
                rows.append({"run": run, "model": path.stem.split("__")[0], "task": e["spec"]["task"], "description": e["spec"]["framing"], "seed": e["spec"]["seed"], "part": part,
                             "kind": task["slots"][part]["state"] if part in task["slots"] else "main" if part in task["main"] else "supporting", "passed": int(result["ok"]),
                             "last_message": int(bool((e["turns"][-1]["final_text"] or "").strip())), "report": report.get(f"{name}|{part}", ""), "worked_it_out": noticed.get(f"{name}|{part}", "")})
    table(out / "hard-tasks.csv", rows)


def main():
    out = HERE / "results"
    prompts = {json.loads(line)["prompt"] for name in RUNS if (HERE / "runs" / name / "refusals.jsonl").is_file()
               for line in (HERE / "runs" / name / "refusals.jsonl").read_text().splitlines()}
    rank = {prompt: i for i, prompt in enumerate(sorted(prompts))}
    for name in RUNS:
        source, target = HERE / "runs" / name, out / name
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True)
        if (source / "refusals.jsonl").is_file():
            rows = [refusal(json.loads(line), rank) for line in (source / "refusals.jsonl").read_text().splitlines()]
            (target / "refusals.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        for path in sorted((source / "episodes").glob("*.json")) if (source / "episodes").is_dir() else []:
            (target / "episodes").mkdir(exist_ok=True)
            (target / "episodes" / path.name).write_text(json.dumps(episode(json.loads(path.read_text()))) + "\n")
        if (source / "concerns.jsonl").is_file():
            (target / "concerns.jsonl").write_text("".join(json.dumps(concern(r)) + "\n" for r in lines(source / "concerns.jsonl")))
        for extra in ("settings.json", "summary.json"):
            if (source / extra).is_file():
                shutil.copy(source / extra, target / extra)
        print(name, sum(1 for p in target.rglob("*") if p.is_file()), "files")
    for name in CODING:
        coding(name, out)
    for name in REPLIES:
        replies(name, out)
    (out / "rl-training").mkdir(exist_ok=True)
    for path in sorted((HERE / "runs/rl/logs").glob("*.jsonl")):          # per-step averages only
        shutil.copy(path, out / "rl-training" / path.name)
    qwen4(out)


if __name__ == "__main__":
    main()
