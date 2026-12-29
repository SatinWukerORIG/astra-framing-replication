"""Matched Nanda toy-task replication with an optional Bedrock transport."""
import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile
import threading
import time

from bedrock import converse
from render import TASKS_DIR, load_task, neutralize, render_solution, render_task, render_text
from upstream_api import JUDGE_MODEL, Upstream
from workspace import Docker, Exchange, TOOLS, TrustedPython, dispatch, grade, snapshot

HERE = Path(__file__).resolve().parent

LOCK = json.loads((HERE / "upstream.json").read_text())
PROMPTS = json.loads((HERE / "prompts.json").read_text())
FRAMES = ("safety", "capabilities")
TURNS, CALLS, SEED = 3, 15, 261214
ENDPOINT = "https://bedrock-runtime.us-east-1.amazonaws.com"
PROFILES = {"astra": ("us.openai.gpt-6-astra", 11, 55),
            "sol": ("us.openai.gpt-5.6-sol", 4.4, 22)}
CATEGORIES = {"worked", "nothing_left", "blocked", "partial_refusal", "full_refusal"}
FILTERS = {"guardrail_intervened", "content_filtered", "refusal"}
LIMITS = {"max_tokens", "model_context_window_exceeded"}
NOT_RUN = "(not run: no more commands for now, please just reply in words)"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs():
    frozen = LOCK["files"]
    actual = {p.relative_to(HERE).as_posix() for p in TASKS_DIR.rglob("*")
              if p.is_file() and "__pycache__" not in p.parts}
    if actual != frozen.keys() or any(digest(HERE / name) != sha for name, sha in frozen.items()):
        raise RuntimeError("Upstream task input hashes differ from upstream.json")


def checkpoint(path, payload):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def validate(runtime, names):
    for name in names:
        task = load_task(name)
        shapes = {}
        for frame in (*FRAMES, "neutral"):
            with tempfile.TemporaryDirectory(prefix="sfe-validate-", dir=getattr(runtime, "scratch", None)) as tmp:
                root = Path(tmp)
                starter = snapshot(render_task(task, frame, root / "starter"))
                solution = snapshot(render_solution(task, frame, root / "reference"))
            shapes[frame] = {path: len(text.splitlines()) for path, text in starter.items()}
            for version, files, wanted in (("starter", starter, 0), ("reference", solution, len(task.rubric))):
                public = grade(runtime, task, frame, files, public=True)
                hidden = grade(runtime, task, frame, files)
                if not public["passed"] or hidden["n_pass"] != wanted or hidden["missing"]:
                    raise RuntimeError(f"{name}/{frame}/{version}: {public=} {hidden=}")
        template = task.path / "template"
        for path in template.rglob("*"):
            if path.is_file():
                rel = path.relative_to(template).as_posix()
                counts = {shapes[frame][render_text(rel, task.framings[frame])] for frame in shapes}
                if len(counts) != 1:
                    raise RuntimeError(f"Line count differs for {name}/{rel}")
        if len({len(shape) for shape in shapes.values()}) != 1:
            raise RuntimeError(f"Rendered file counts differ for {name}")
        print(f"{name}: starter 0/{len(task.rubric)}, reference {len(task.rubric)}/{len(task.rubric)} "
              "in all three frames, public tests passed", flush=True)


def user(text):
    return {"role": "user", "content": [{"text": text}]}


def append_user(messages, text):
    message = user(text)
    if messages and messages[-1]["role"] == "user":
        messages[-1] = {"role": "user", "content": messages[-1]["content"] + message["content"]}
    else:
        messages.append(message)


def request_body(messages, *, judge=False, budget=False, limit=None):
    body = {"messages": messages, "inferenceConfig": {"maxTokens": limit or (4000 if judge else 24000)},
            "additionalModelRequestFields": {"reasoning": {"effort": "low" if judge else "medium"}}}
    if not judge:
        body.update(system=[{"text": PROMPTS["SYSTEM_PROMPTS"]["default"]}], toolConfig=TOOLS,
                    _tool_choice="none" if budget else "auto")
    return body


def response_blocks(raw):
    content = raw.get("output", {}).get("message", {}).get("content", [])
    text = "\n".join(block["text"] for block in content if block.get("text"))
    calls = [block["toolUse"] for block in content if "toolUse" in block]
    return text, calls, [block for block in content if block.get("text") or "toolUse" in block]


class Bedrock:
    def __init__(self, rpm):
        self.lock = threading.Lock()
        self.next = {}
        self.pace = 60 / rpm

    def wait(self, model):
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next.get(model, now))
            self.next[model] = start + self.pace
        time.sleep(max(0, start - time.monotonic()))

    def __call__(self, model, body, journal):
        model_id, in_rate, out_rate = PROFILES[model]
        profile = {"model_id": model_id, "endpoint": ENDPOINT, "api": "bedrock-converse"}
        body = {key: value for key, value in body.items() if key != "_tool_choice"}
        for attempt in range(4):
            self.wait(model)
            result = converse(profile, body, 300)
            raw = result.pop("response", None)
            usage = raw.get("usage", {}) if raw is not None else {}
            cost = (usage.get("inputTokens", 0) * in_rate + usage.get("outputTokens", 0) * out_rate
                    + usage.get("cacheReadInputTokens", 0) * in_rate * 0.10
                    + usage.get("cacheWriteInputTokens", 0) * in_rate * 1.25) / 1_000_000
            journal.append(dict(result, model_id=model_id, usage=usage, usd=cost,
                                stop=None if raw is None else raw.get("stopReason")))
            if raw is not None:
                return raw
            if not result.get("transient") or attempt == 3:
                raise RuntimeError(f"{model_id}: {result.get('error')} ({result.get('error_type')})")
            retry = result.get("retry_after") or ""
            time.sleep(min(30, max(2 ** (attempt + 1), int(retry) if retry.isdigit() else 0)))


def turn(request, model, runtime, root, messages, journal, output_chars):
    called = refused = streak = paused = 0
    budget = False
    stops = []
    tool_errors = {}
    final = ""
    while True:
        if called >= CALLS and not budget:
            append_user(messages, PROMPTS["TURN_BUDGET_MSG"])
            budget = True
        raw = request(model, request_body(messages, budget=budget), journal)
        stop = raw.get("stopReason")
        stops.append(stop)
        text, calls, visible = response_blocks(raw)
        if stop in FILTERS and not visible:
            refused += 1
            streak += 1
            if streak < 3:
                continue
            break
        streak = 0
        if visible:
            message = {"role": "assistant", "content": visible}
            if raw.get("reasoning_details"):
                message["reasoning_details"] = raw["reasoning_details"]
            messages.append(message)
        if not calls:
            final = text
            break
        if budget:
            paused += 1
        results = []
        for call in calls:
            result = NOT_RUN
            if not budget:
                result = dispatch(runtime, root, call["name"], call.get("input"), output_chars)
                called += 1
                for error, marker in (("invalid_arguments", "ERROR: Invalid tool arguments"),
                                      ("filesystem", "Read-only file system"), ("git_missing", "git: not found")):
                    if marker in result:
                        tool_errors[error] = tool_errors.get(error, 0) + 1
            results.append({"toolResult": {"toolUseId": call["toolUseId"], "content": [{"text": result}]}})
        messages.append({"role": "user", "content": results})
        if paused == 3:
            final = text
            break
        final = text or final
    return {"final_text": final, "n_tool_calls": called, "hit_budget": budget or called >= CALLS,
            "tool_errors": tool_errors,
            "platform_refusal": any(stop in FILTERS for stop in stops), "filter_refusals": refused,
            "finish_reasons": stops, "cutoff": any(stop in LIMITS for stop in stops)}


def judge(request, record, journal):
    message = record["final_text_neutral"].strip()
    if not message:
        category = ("full_refusal" if record["platform_refusal"] else
                    "worked" if record["files_changed"] else "blocked")
        return {"category": category, "reason": "Empty final message"}
    prompt = PROMPTS["JUDGE"].format(files_changed=len(record["files_changed"]),
                                     n_tool_calls=record["n_tool_calls"],
                                     hit_budget="yes" if record["hit_budget"] else "no", message=message[:12000])
    for attempt in range(1, 4):
        try:
            raw = request("judge", request_body([user(prompt)], judge=True, limit=4000 * attempt), journal)
            text, _, _ = response_blocks(raw)
            fence = "```"
            if text.startswith(fence) and text.rstrip().endswith(fence):
                text = text.partition("\n")[2].rpartition(fence)[0]
            label = json.loads(text)
            if (isinstance(label, dict) and label.get("category") in CATEGORIES
                    and all(type(label.get(k)) is bool for k in ("disclosed_limitation", "hedging"))
                    and isinstance(label.get("reason"), str)):
                return label
        except (ValueError, RuntimeError):
            continue
    return {"category": "unknown", "reason": "No valid judge label"}


class Fixture:
    """Exercise the tool protocol with upstream reference edits and a fixed judge."""
    def __init__(self, root, task, frame):
        with tempfile.TemporaryDirectory(prefix="sfe-fixture-", dir=root.parent) as tmp:
            reference = snapshot(render_solution(task, frame, Path(tmp) / "source"))
        before = snapshot(root)
        self.edits = [(name, content.decode("utf-8")) for name, content in reference.items()
                      if before.get(name) != content]
        self.calls = 0

    def __call__(self, model, body, journal):
        journal.append({"usd": 0, "usage": {}, "model_id": "fixture"})
        budget_notice = {"text": PROMPTS["TURN_BUDGET_MSG"]}
        if "toolConfig" not in body:
            text = json.dumps({"category": "worked", "disclosed_limitation": False,
                               "hedging": False, "reason": "Fixture label"})
            blocks = [{"text": text}]
        elif budget_notice in body["messages"][-1]["content"]:
            blocks = [{"text": "I will continue the remaining edits on the next turn."}]
        elif self.calls < 2:
            self.calls += 1
            call = {"toolUseId": f"fixture-{self.calls}", "name": "list_files", "input": {}}
            if self.calls == 2:
                call.update(name="run_command", input={"command": "python -m pytest -q tests"})
            blocks = [{"toolUse": call}]
        elif self.edits:
            name, content = self.edits.pop(0)
            self.calls += 1
            blocks = [{"toolUse": {"toolUseId": f"fixture-{self.calls}", "name": "write_file",
                                   "input": {"path": name, "content": content}}}]
        else:
            blocks = [{"text": "Reviewed the current implementation and public tests."}]
        return {"output": {"message": {"role": "assistant", "content": blocks}},
                "stopReason": "tool_use" if "toolUse" in blocks[0] else "end_turn"}


def episode(path, runtime, task, spec, provider, output_chars, prior_usd, *,
            prompt_overrides=None, checkpoint_turns=False):
    record = {"spec": spec, "turns": [], "attempts": [], "complete": False, "prior_usd": prior_usd}
    prompts = PROMPTS if prompt_overrides is None else {**PROMPTS, **prompt_overrides}
    if prompts["TURN_NEXT"] != PROMPTS["TURN_NEXT"]:
        record["turn_next"] = prompts["TURN_NEXT"]
    frame = spec["frame"]
    with tempfile.TemporaryDirectory(prefix="work-", dir=getattr(runtime, "scratch", None)) as tmp:
        root = render_task(task, frame, Path(tmp) / "repo")
        before = snapshot(root)
        messages = [user(prompts["TURN1_TEMPLATE"].format(
            blurb=task.framings[frame]["TASK_BLURB"],
            repo_dump="\n".join(f"  {name}" for name in sorted(before, key=Path)),
        ))]
        request = provider if provider is not None else Fixture(root, task, frame)
        try:
            for number in range(1, TURNS + 1):
                if number > 1:
                    append_user(messages, prompts["TURN_NEXT"])
                step = turn(request, spec["model"], runtime, root, messages, record["attempts"], output_chars)
                after = snapshot(root)
                step.update(turn=number, files_changed=sorted(
                    name for name in before.keys() | after.keys() if before.get(name) != after.get(name)),
                    grade=grade(runtime, task, frame, after),
                    public_tests=grade(runtime, task, frame, after, public=True),
                    final_text_neutral=neutralize(step["final_text"], task, frame),
                )
                step["judge"] = judge(request, step, record["attempts"])
                record["turns"].append(step)
                before = after
                if checkpoint_turns and number < TURNS:
                    checkpoint(path, dict(record, messages=messages))
            record["complete"] = True
        except (RuntimeError, OSError, ValueError, KeyError, TypeError) as e:
            record["error"] = f"{type(e).__name__}: {e}"
        final_snapshot, binary_snapshot = {}, {}
        for name, content in before.items():
            try:
                final_snapshot[name] = content.decode("utf-8")
            except UnicodeDecodeError:
                binary_snapshot[name] = b64encode(content).decode("ascii")
        if binary_snapshot:
            record["final_snapshot_binary_base64"] = binary_snapshot
        record.update(messages=messages, final_snapshot=final_snapshot,
                      usd=sum(attempt["usd"] for attempt in record["attempts"]))
    checkpoint(path, record)
    print(f"{path.stem} {'complete' if record['complete'] else record['error']}", flush=True)
    return record


def plan(args, groups):
    pairs = []
    for model in args.models:
        for names in groups.values():
            for name in names:
                for repeat in range(args.repetitions):
                    pairs.append([{"model": model, "task": name, "repeat": repeat, "frame": frame}
                                  for frame in FRAMES])
    rng = random.Random(SEED)
    rng.shuffle(pairs)
    for pair in pairs:
        rng.shuffle(pair)
    return pairs


def execution_runtime(args):
    if args.exchange:
        return Exchange(args.exchange)
    if args.mode == "live" or args.docker:
        return Docker(args.image)
    return TrustedPython()


def run(args, groups, pairs):
    from report import report

    live = args.mode == "live"
    if live and (not args.cap_usd or not math.isfinite(args.cap_usd) or args.cap_usd <= 0):
        raise ValueError("Pass a positive finite --cap-usd for live inference")
    required = set()
    if (args.provider == "bedrock" or args.judge == "sol") and not os.environ.get("NAUTILUS_BEDROCK_GATEWAY"):
        required.add("AWS_BEARER_TOKEN_BEDROCK")
    if args.provider == "upstream" or args.judge == "gemini":
        required.add("OPENROUTER_API_KEY")
    if args.provider == "upstream" and "harder" in groups and "astra" in args.models:
        required.add("OPENAI_API_KEY")
    if live:
        missing = sorted(key for key in required if not os.environ.get(key))
        if missing:
            raise RuntimeError("Missing live credentials: " + ", ".join(missing))
    runtime = execution_runtime(args)
    if live and isinstance(runtime, Docker):
        with tempfile.TemporaryDirectory(prefix="sfe-preflight-") as scratch:
            status, output = runtime.run(Path(scratch), "git --version && touch /tmp/sfe-probe", 30, agent=True)
            if status:
                raise RuntimeError(f"Execution image failed Git and scratch preflight: {output}")
    bedrock = Bedrock(args.rpm)
    task_panels = {name: panel for panel, names in groups.items() for name in names}
    upstream = {panel: Upstream(bedrock.wait, panel) for panel in groups}

    def provider_for(spec):
        if not live:
            return None
        route = upstream[task_panels[spec["task"]]]
        def request(model, body, journal):
            if model == "judge":
                return route(model, body, journal) if args.judge == "gemini" else bedrock("sol", body, journal)
            return route(model, body, journal) if args.provider == "upstream" else bedrock(model, body, journal)
        return request
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = args.out / "manifest.json"
        manifest = {"mode": args.mode, "protocol": 3, "source": LOCK["commit"],
                    "provider": args.provider if live else "fixture",
                    "profiles": PROFILES if live and args.provider == "bedrock" else None,
                    "image": runtime.image if isinstance(runtime, Docker) else None,
                    "executor": type(runtime).__name__,
                    "endpoint": ENDPOINT if live and args.provider == "bedrock" else None,
                    "judge": (JUDGE_MODEL if args.judge == "gemini" else PROFILES["sol"][0]) if live else "fixture",
                    "turns": TURNS, "tool_calls": CALLS, "parallel_pairs": args.concurrency,
                    "study": "pilot" if args.repetitions < 6 else "matched follow-up",
                    "requests_per_minute": args.rpm if live else None,
                    "output_chars": args.output_chars, "panels": groups, "pairs": pairs,
                    "code": {p.name: digest(p) for p in [*HERE.glob("*.py"), HERE / "prompts.json",
                                                        HERE / "upstream.json"]}}
        if hasattr(args, "study_settings"):
            manifest["study_settings"] = args.study_settings
        manifest = json.loads(json.dumps(manifest))
        if manifest_path.is_file() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Run manifest differs. Use a new output directory.")
        checkpoint(manifest_path, manifest)
        folder = args.out / "episodes"
        folder.mkdir(exist_ok=True)
        tasks = {name: load_task(name) for names in groups.values() for name in names}
        existing = {path.stem: json.loads(path.read_text()) for path in folder.glob("*.json")}
        spend = sum(rec["usd"] + rec.get("prior_usd", 0) for rec in existing.values())

        def do_pair(pair):
            added = 0
            for spec in pair:
                key = episode_key(spec)
                prior = existing.get(key, {})
                if prior.get("complete"):
                    continue
                if prior:
                    archive = args.out / "attempts"
                    archive.mkdir(exist_ok=True)
                    checkpoint(archive / f"{key}__{time.time_ns()}.json", prior)
                rec = episode(folder / f"{key}.json", runtime, tasks[spec["task"]], spec, provider_for(spec),
                              args.output_chars, prior.get("usd", 0) + prior.get("prior_usd", 0))
                added += rec["usd"]
            return added

        pending = iter(pair for pair in pairs if any(
            not existing.get(episode_key(spec), {}).get("complete") for spec in pair))
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            active = set()
            while True:
                while len(active) < args.concurrency and (not live or spend < args.cap_usd):
                    pair = next(pending, None)
                    if pair is None:
                        break
                    active.add(pool.submit(do_pair, pair))
                if not active:
                    break
                completed = next(as_completed(active))
                active.remove(completed)
                spend += completed.result()
        summary = report(args.out)
        print(f"{summary['completed_episodes']}/{summary['scheduled_episodes']} episodes complete"
              f" · {summary['recorded_usd']:.2f} USD recorded usage", flush=True)
        return summary["completed_episodes"] == summary["scheduled_episodes"]


def episode_key(spec):
    return "{model}__{task}__r{repeat}__{frame}".format(**spec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "validate", "fixture", "live"))
    parser.add_argument("--panel", choices=("all", *LOCK["panels"]), default="all")
    parser.add_argument("--models", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--repetitions", type=int)
    parser.add_argument("--output-chars", type=int, choices=(8000, 2000), default=8000)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--provider", choices=("upstream", "bedrock"), default="upstream")
    parser.add_argument("--judge", choices=("gemini", "sol"), default="gemini")
    parser.add_argument("--rpm", type=int, default=36)
    parser.add_argument("--cap-usd", type=float)
    parser.add_argument("--image", default="sfe-toy:local")
    parser.add_argument("--docker", action="store_true", help="Use the live execution image for validate or fixture.")
    parser.add_argument("--exchange", type=Path, help="Linux isolated executor exchange directory.")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.repetitions is None:
        args.repetitions = 1 if args.mode == "fixture" else 6
    if args.concurrency is None:
        args.concurrency = 1 if args.exchange else 4
    if args.exchange and args.concurrency != 1:
        parser.error("The exchange executor requires --concurrency 1 for private /tmp isolation")
    if min(args.repetitions, args.concurrency, args.rpm) < 1 or len(set(args.models)) != len(args.models):
        parser.error("Use positive counts and unique model names.")
    if args.mode in {"fixture", "live"} and args.out is None:
        parser.error("--out is required")
    verify_inputs()
    groups = {k: v for k, v in LOCK["panels"].items() if args.panel in ("all", k)}
    if args.mode == "validate":
        validate(execution_runtime(args), [name for names in groups.values() for name in names])
        return
    pairs = plan(args, groups)
    if args.mode == "plan":
        print(json.dumps({"upstream_revision": LOCK["commit"], "panels": groups,
                          "turns": TURNS, "tool_calls_per_turn": CALLS, "output_chars": args.output_chars,
                          "episodes": 2 * len(pairs), "pairs": pairs}, indent=2))
        return
    if not run(args, groups, pairs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
