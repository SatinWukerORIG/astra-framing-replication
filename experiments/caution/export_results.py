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


if __name__ == "__main__":
    main()
