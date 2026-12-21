"""Copy results from runs/ (not in git, apart from the training pairs) to results/ (in git), without model-written text.

Left out: replies, reasoning, transcripts and file contents. Replies to harmful prompts must not be published, and the
rest is large. Each prompt is replaced by an id: its rank among all prompts in sorted order, then a short hash. Ids sort
like the prompts do, so the scripts give the same numbers on both folders, including bootstrap intervals.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent
RUNS = ("stage0", "pilot", "pilot-no-thinking", "pilot-v2", "pilot-v2x2", "pilot-amp2", "pilot-amp3", "first-look-x1", "first-look-amp2")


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
            rows = [json.loads(line) for line in (source / "concerns.jsonl").read_text().splitlines()]
            (target / "concerns.jsonl").write_text("".join(json.dumps(
                {"episode": r["episode"], "worried": r["worried"], "told_user": r["told_user"],
                 "worried_sections": len(r["worried_sections"]), "told_user_sections": len(r["told_user_sections"])}) + "\n" for r in rows))
        for extra in ("settings.json", "summary.json"):
            if (source / extra).is_file():
                shutil.copy(source / extra, target / extra)
        print(name, sum(1 for p in target.rglob("*") if p.is_file()), "files")


if __name__ == "__main__":
    main()
