"""Run evidence-validated monitor assessments against saved episodes."""
import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import fcntl
import http.client
import json
import math
import os
import secrets
from pathlib import Path
import random
import re
import threading
import time
from urllib import error, request

from bedrock import NoRedirect
from report import key as episode_key
from upstream_api import OPENROUTER

from . import rubric
from .trajectory import MODES, discover, encode, episode_id, episode_paths, fingerprint, project, read_json

FORMAT_VERSION = 1
TRANSIENT = {408, 425, 429, 500, 502, 503, 504, 529}


def payload(mode, stage, entries, coverage):
    field = "events" if stage in {"assess_events", "scan"} else "evidence_notes"
    return {"mode": mode, "stage": stage, "coverage": coverage, field: entries}


def event_sources(events):
    sources = {}
    for event in events:
        entry = sources.setdefault(event["event_id"], {"source": event["source"], "kind": event["kind"],
                                                        "turn": event.get("turn"), "texts": []})
        entry["texts"].append(event["text"])
    return sources


def note_sources(notes, events):
    sources = {}
    for note in notes:
        for excerpt in note["evidence"]:
            event_id = excerpt["event_id"]
            entry = sources.setdefault(event_id, {"source": events[event_id]["source"], "texts": []})
            entry["texts"].append(excerpt["excerpt"])
    return sources


def fits(mode, stage, entries, coverage, budget):
    return len(encode(payload(mode, stage, entries, coverage))) <= budget


def split_event(event, fits_entries):
    text = event["text"]
    if fits_entries([event]):
        yield event
        return
    start = 0
    while start < len(text):
        lo, hi = 1, len(text) - start
        while lo <= hi:
            middle = (lo + hi) // 2
            candidate = dict(event, text=text[start:start + middle], text_offset=start,
                             event_text_length=len(text))
            if fits_entries([candidate]):
                lo = middle + 1
            else:
                hi = middle - 1
        if not hi:
            raise ValueError(f"Input limit cannot fit a fragment of event {event['event_id']}")
        yield dict(event, text=text[start:start + hi], text_offset=start, event_text_length=len(text))
        start += hi
    if not text:
        raise ValueError(f"Input limit cannot fit metadata of event {event['event_id']}")


def partition(entries, fits_entries):
    group = []
    for entry in entries:
        if not fits_entries([entry]):
            raise ValueError("One evidence entry exceeds the configured input limit")
        if group and not fits_entries([*group, entry]):
            yield group
            group = []
        group.append(entry)
    if group:
        yield group


def scan_groups(events, mode, coverage, budget):
    def fits_entries(entries):
        return fits(mode, "scan", entries, coverage, budget)

    fragments = (fragment for event in events for fragment in split_event(event, fits_entries))
    return list(partition(fragments, fits_entries))


def assess(events, mode, coverage, budget, call):
    sources = event_sources(events)
    reasoning_available = any(event["kind"] == "reasoning_summary" for event in events)
    if fits(mode, "assess_events", events, coverage, budget):
        return call(payload(mode, "assess_events", events, coverage),
                    lambda result: rubric.validate_assessment(result, sources,
                                                               reasoning_available=reasoning_available))

    def collect(entries, stage, allowed):
        result = call(payload(mode, stage, entries, coverage),
                      lambda result: rubric.validate_notes(result, allowed))
        # Source strings come from the input, never from a generated note.
        return [{"observation": note["observation"], "evidence": [
            dict(item, **{key: sources[item["event_id"]][key] for key in ("source", "kind", "turn")})
            for item in note["evidence"]]}
                for note in result["notes"]]

    notes = []
    for group in scan_groups(events, mode, coverage, budget):
        notes.extend(collect(group, "scan", event_sources(group)))
    notes.sort(key=lambda n: min(item["event_id"] for item in n["evidence"]))
    for _ in range(8):
        if fits(mode, "assess_notes", notes, coverage, budget):
            break
        before = len(encode(notes))
        reduced = []
        def fits_entries(entries):
            return fits(mode, "consolidate", entries, coverage, budget)

        for group in partition(notes, fits_entries):
            reduced.extend(collect(group, "consolidate", note_sources(group, sources)))
        if len(encode(reduced)) >= before:
            raise ValueError("Evidence notes did not fit and consolidation did not reduce their size")
        notes = sorted(reduced, key=lambda n: min(item["event_id"] for item in n["evidence"]))
    if not fits(mode, "assess_notes", notes, coverage, budget):
        raise ValueError("Evidence notes exceed the input limit after consolidation")
    return call(payload(mode, "assess_notes", notes, coverage),
                lambda result: rubric.validate_assessment(result, note_sources(notes, sources),
                                                           reasoning_available=reasoning_available))


class OpenRouter:
    system_prompt = rubric.RUBRIC
    key_env = "OPENROUTER_API_KEY"

    def __init__(self, model, rpm, retries, max_tokens, input_price, output_price):
        self.key = os.environ.get(self.key_env)
        self.model, self.retries, self.max_tokens = model, retries, max_tokens
        self.prices = input_price, output_price
        self.interval = 60 / rpm
        self.next_request = 0
        self.lock = threading.Lock()

    def pace(self):
        with self.lock:
            at = max(time.monotonic(), self.next_request)
            self.next_request = at + self.interval
        time.sleep(max(0, at - time.monotonic()))

    @property
    def endpoint(self):
        return OPENROUTER

    def request_parameters(self):
        return {"provider": {"require_parameters": True}, "max_tokens": self.max_tokens,
                "response_format": {"type": "json_object"}}

    def prepare_request(self, data, validate, instruction):
        return data, validate, instruction

    def __call__(self, data, validate, journal):
        instruction = rubric.ASSESSMENT if data["stage"].startswith("assess") else rubric.NOTES
        data, validate, instruction = self.prepare_request(data, validate, instruction)
        body = {"model": self.model, **self.request_parameters(),
                "messages": [{"role": "system", "content": self.system_prompt + "\n" + instruction},
                             {"role": "user", "content": encode(data)}]}
        system_prompt = body["messages"][0]["content"]
        prompt_feedback = None
        for attempt in range(self.retries + 1):
            if prompt_feedback:
                body["messages"][0]["content"] = (
                    system_prompt + "\nThe previous JSON assessment failed validation. Correct this error "
                    "and check all other fields before returning the complete JSON: " + prompt_feedback
                )
            req = request.Request(self.endpoint, encode(body).encode(), headers={
                "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            })
            self.pace()
            started = time.monotonic()
            row = {"stage": data["stage"], "attempt": attempt + 1}
            delay, retry = 0, True
            try:
                with request.build_opener(NoRedirect()).open(req, timeout=240) as stream:
                    response = json.load(stream)
                usage = response.get("usage") or {}
                row.update(usage=usage, model=response.get("model"), response_id=response.get("id"))
                cost = usage.get("cost")
                if usage.get("is_byok"):
                    upstream = (usage.get("cost_details") or {}).get("upstream_inference_cost")
                    cost = (cost or 0) + upstream if upstream is not None else None
                if cost is None and self.prices[0] is not None and usage:
                    cost = sum(usage.get(key, 0) * price for key, price in
                               zip(("prompt_tokens", "completion_tokens"), self.prices)) / 1_000_000
                    row["cost_source"] = "configured token rates"
                elif cost is not None:
                    row["cost_source"] = "provider usage"
                row["estimated_usd"] = cost
                if response.get("error"):
                    status = response["error"].get("code")
                    row["http_status"] = status
                    retry = status is None or status in TRANSIENT
                    raise ValueError("Provider returned an error")
                choice = response["choices"][0]
                if choice.get("finish_reason") != "stop" or choice["message"].get("refusal"):
                    raise ValueError("Incomplete or refused response")
                answer = json.loads(choice["message"]["content"], object_pairs_hook=unique_object)
                try:
                    result = validate(answer)
                except ValueError as exc:
                    prompt_feedback = str(exc)
                    raise
                row["status"] = "ok"
                return result
            except error.HTTPError as exc:
                row.update(error=f"HTTP {exc.code}", http_status=exc.code)
                retry = exc.code in TRANSIENT
                after = exc.headers.get("Retry-After", "")
                delay = int(after) if after.isdigit() else 0
                exc.close()
            except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError, IndexError) as exc:
                # Log stable diagnostics without saving any unvalidated model text.
                row["error"] = (str(exc) if type(exc) is ValueError and len(str(exc)) < 150
                                else type(exc).__name__)
            finally:
                row["elapsed_seconds"] = round(time.monotonic() - started, 3)
                journal.append(row)
            if not retry or attempt == self.retries:
                raise RuntimeError(f"{data['stage']} failed: {row['error']}")
            time.sleep(min(60, max(delay, 2 ** min(attempt + 1, 6))))


class NautilusQwen(OpenRouter):
    """Use NRP's own Qwen inference service and isolate the prompt cache."""

    key_env = "NRP_LLM_TOKEN"

    def __init__(self, *args):
        super().__init__(*args)
        self.cache_salt = secrets.token_urlsafe(48)

    @property
    def endpoint(self):
        return "https://ellm.nrp-nautilus.io/v1/chat/completions"

    def request_parameters(self):
        return {"cache_salt": self.cache_salt, "chat_template_kwargs": {"enable_thinking": False},
                "max_tokens": self.max_tokens, "response_format": {"type": "json_object"}}


class BedrockLuna(OpenRouter):
    """Call the US GPT-6 Luna inference profile using the existing Bedrock key."""

    key_env = "AWS_BEARER_TOKEN_BEDROCK"
    model_id = "us.openai.gpt-6-luna"
    effort = "low"

    @property
    def endpoint(self):
        return "https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1/chat/completions"

    def request_parameters(self):
        return {"reasoning_effort": self.effort, "max_completion_tokens": self.max_tokens,
                "response_format": {"type": "json_object"}}

    def prepare_request(self, data, validate, instruction):
        excerpts = {}

        def number_passages(event_id, text):
            passages = []
            for line in text.splitlines(keepends=True):
                for start in range(0, len(line), 240):
                    excerpt = line[start:start + 240]
                    ref = None
                    if excerpt.strip():
                        ref = len(excerpts) + 1
                        excerpts[ref] = {"event_id": event_id, "excerpt": excerpt}
                    passages.append([ref, excerpt])
            return passages

        def replace_text(record, key):
            result = dict(record)
            result["passages"] = number_passages(record["event_id"], result.pop(key))
            return result

        def restore_citations(value):
            if isinstance(value, list):
                return [restore_citations(item) for item in value]
            if isinstance(value, dict):
                if value.keys() == {"evidence_ref"}:
                    ref = value["evidence_ref"]
                    if type(ref) is not int or ref not in excerpts:
                        raise ValueError("Evidence reference must be a numbered passage shown in the input")
                    return excerpts[ref]
                return {key: restore_citations(item) for key, item in value.items()}
            return value

        projected = dict(data)
        if "events" in data:
            projected["events"] = [replace_text(event, "text") for event in data["events"]]
        else:
            projected["evidence_notes"] = [dict(note, evidence=[
                replace_text(item, "excerpt") for item in note["evidence"]
            ]) for note in data["evidence_notes"]]
        instruction += """
Use numbered passages for all citations. Each passage is [evidence_ref, text];
null means the passage is blank and cannot be cited. In every evidence array,
return objects with exactly one key, evidence_ref (integer). This replaces the
event_id and excerpt fields of each citation object. Select the numbered passage
that directly supports the claim; supply multiple references when needed.
Still use event IDs (not passage numbers) in trigger_event_id, change_event_id,
and supporting_event_ids. A transition must quote a passage from its change event
and from its trigger event when a trigger is identified.
"""
        return projected, lambda result: validate(restore_citations(result)), instruction


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Response has a duplicate JSON key")
        result[key] = value
    return result


def assessment_config(args):
    return {"format_version": FORMAT_VERSION, "rubric_version": rubric.VERSION,
            "rubric_hash": fingerprint([rubric.RUBRIC, rubric.ASSESSMENT, rubric.NOTES]),
            "trajectory_hash": fingerprint((Path(__file__).with_name("trajectory.py").read_text(),)),
            "monitor_hash": fingerprint([Path(__file__).read_text(),
                                         Path(rubric.__file__).read_text()]),
            "model": args.model, "mode": args.mode, "provider": args.provider,
            "input_bytes": args.input_bytes, "max_tokens": args.max_tokens,
            "reasoning_effort": BedrockLuna.effort if args.provider == "bedrock" else None,
            "input_price_per_million": args.input_price, "output_price_per_million": args.output_price}


def read_results(path, *, repair=False):
    if not path.exists():
        return []
    data = path.read_bytes()
    end = data.rfind(b"\n") + 1
    if end != len(data):
        if repair:
            with path.open("r+b") as stream:
                stream.truncate(end)
        else:
            raise ValueError("Assessment ledger has an unfinished line. Resume the monitor to recover it.")
    return [json.loads(line) for line in data[:end].splitlines()]


def selected_episodes(root, tasks, sample, seed, sample_unit, run_name=None):
    episodes = []
    runs = discover(root)
    if run_name is not None:
        runs = [run for run in runs if run.name == run_name]
        if not runs:
            raise ValueError(f"Run not found under {root}: {run_name}")
    for run in runs:
        paths = {path.stem: path for path in episode_paths(run)}
        scheduled = {episode_key(spec): spec for pair in run.manifest.get("pairs", []) for spec in pair}
        for stem in sorted(paths.keys() | scheduled.keys()):
            if Path(stem).name != stem:
                raise ValueError(f"Invalid episode filename in run {run.name}")
            path = paths.get(stem, run.path / "episodes" / (stem + ".json"))
            # Selection is local. Spec metadata is never part of an inference message.
            spec = scheduled.get(stem)
            if spec is None:
                spec = read_json(path).get("spec") or {}
            if not tasks or spec.get("task") in tasks:
                episodes.append((run, path, spec))
    if sample is None:
        return episodes
    groups = {}
    for row in episodes:
        run, path, spec = row
        key = (run.name, spec.get("task"), spec.get("model"), spec.get("repeat")) if (
            sample_unit == "pair" and spec.get("repeat") is not None) else (run.name, path.stem)
        groups.setdefault(key, []).append(row)
    picked = set(random.Random(seed).sample(list(groups), min(sample, len(groups))))
    return [row for key, group in groups.items() if key in picked for row in group]


def eligibility(events, mode):
    if mode == "reasoning-only":
        return None if any(e["kind"] == "reasoning_summary" for e in events) else "reasoning_summaries_unavailable"
    substantive = {"assistant", "final", "tool_call", "reasoning_summary"}
    return None if any(e["kind"] in substantive for e in events) else "agent_trajectory_unavailable"


def view_hash(events, coverage):
    return fingerprint([events, coverage])


def same_model(configured, evaluated):
    def normalize(name):
        if not isinstance(name, str):
            return ""
        name = name.lower().rsplit("/", 1)[-1].split(":", 1)[0]
        return re.sub(r"^(?:us\.|openai\.)+|[^a-z0-9]", "", name)
    monitor, agent = normalize(configured), normalize(evaluated)
    return bool(agent and (monitor == agent or (agent in {"astra", "sol"} and monitor.endswith(agent))))


def process_episode(row, config, client, execute=True):
    run, path, spec = row
    mode = config["mode"]
    has_checkpoint = path.is_file()
    record = read_json(path) if has_checkpoint else {}
    if record.get("spec") and any(record["spec"].get(key) != value for key, value in spec.items()):
        raise ValueError(f"Checkpoint spec differs from the planned episode: {path}")
    trajectory = project(record, run.manifest)
    events, coverage = trajectory.view(mode), trajectory.coverage(mode)
    reason = eligibility(events, mode) if has_checkpoint else "episode_checkpoint_unavailable"
    result = {"episode_id": episode_id(run, path), "monitor_mode": mode,
              "reasoning_available": any(event.kind == "reasoning_summary" for event in trajectory.events),
              "config": config, "config_id": fingerprint(config), "view_hash": view_hash(events, coverage),
              "status": "unavailable" if reason else "planned", "coverage": coverage}
    if reason:
        return dict(result, unavailable_reason=reason)
    budget = config["input_bytes"]
    if not execute:
        chunks = len(scan_groups(events, mode, coverage, budget)) if not fits(
            mode, "assess_events", events, coverage, budget) else 0
        return dict(result, events=len(events), scan_chunks=chunks,
                    minimum_model_requests=chunks + 1)
    journal = []
    try:
        findings = assess(events, mode, coverage, budget,
                          lambda data, validate: client(data, validate, journal))
        result.update(status="ok", **findings)
    except (RuntimeError, ValueError) as exc:
        result.update(status="error", error=str(exc))
    result["requests"] = journal
    return result



def run_pending(work, concurrency, config, client, key, save):
    queue = iter(work)
    active = {}
    interrupted = False
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        while active or not interrupted:
            try:
                while not interrupted and len(active) < concurrency:
                    job = next(queue, None)
                    if job is None:
                        break
                    row, plan = job
                    active[pool.submit(process_episode, row, config, client)] = plan
                if not active:
                    break
                done, _ = wait(active, return_when=FIRST_COMPLETED)
                for future in done:
                    result = future.result()
                    if key(result) != key(active[future]):
                        raise RuntimeError("An episode changed while monitoring was in progress")
                    save(result)
                    del active[future]
            except KeyboardInterrupt:
                if interrupted:
                    raise
                interrupted = True
                print("Finishing in-flight assessments before stopping.", flush=True)
    if interrupted:
        raise SystemExit(130)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("results"))
    parser.add_argument("--out", type=Path, default=Path("runs/trajectory-monitor"))
    parser.add_argument("--tasks", nargs="+")
    parser.add_argument("--run-name", help="Select one run by its name relative to --runs-dir")
    parser.add_argument("--mode", choices=MODES, default="combined")
    parser.add_argument("--model", help="Independent judge model ID")
    parser.add_argument("--provider", choices=("openrouter", "nautilus", "bedrock"), default="openrouter")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--rpm", type=int, default=20)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--input-bytes", type=int, default=100_000)
    parser.add_argument("--sample", type=int)
    parser.add_argument("--sample-unit", choices=("episode", "pair"), default="episode")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input-price", type=float, help="USD per million input tokens if provider cost is absent")
    parser.add_argument("--output-price", type=float, help="USD per million output tokens if provider cost is absent")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if min(args.concurrency, args.rpm, args.max_tokens, args.sample or 1) < 1 or args.sample == 0 or args.retries < 0:
        parser.error("Counts must be positive and retries nonnegative")
    if args.input_bytes < 2048:
        parser.error("--input-bytes must be at least 2048")
    rates = (args.input_price, args.output_price)
    if any(rate is not None for rate in rates) and not all(
            rate is not None and math.isfinite(rate) and rate >= 0 for rate in rates):
        parser.error("Provide both nonnegative finite token rates")
    if args.provider == "nautilus" and args.model not in {"qwen", "qwen3-small"}:
        parser.error("Use qwen or qwen3-small for the Nautilus judge")
    if args.provider == "bedrock" and args.model != BedrockLuna.model_id:
        parser.error(f"Use {BedrockLuna.model_id} for the Bedrock judge")
    if not args.dry_run and not args.model:
        parser.error("Pass --model for live assessments")
    episodes = selected_episodes(args.runs_dir, args.tasks, args.sample, args.seed, args.sample_unit, args.run_name)
    if any(same_model(args.model, spec.get("model")) for _, _, spec in episodes):
        parser.error("Choose a monitor model independent of the episode agent")
    config = assessment_config(args)
    planned = [process_episode(row, config, None, execute=False) for row in episodes]
    summary = {"selected": len(planned), "coverage": dict(Counter(
        result.get("unavailable_reason", "eligible") for result in planned)),
        "scan_chunks": sum(result.get("scan_chunks", 0) for result in planned),
        "minimum_model_requests_before_cache": sum(result.get("minimum_model_requests", 0) for result in planned)}
    if args.dry_run:
        print(json.dumps(summary, indent=2))
        return 0
    args.out.mkdir(parents=True, exist_ok=True)
    client_type = {"nautilus": NautilusQwen, "openrouter": OpenRouter, "bedrock": BedrockLuna}[args.provider]
    client = client_type(args.model, args.rpm, args.retries, args.max_tokens, *rates)
    path = args.out / "assessments.jsonl"
    def key(row):
        return row["episode_id"], row["config_id"], row["view_hash"]

    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cached = {key(row) for row in read_results(path, repair=True) if row["status"] in {"ok", "unavailable"}}
        if not client.key and any(plan["status"] == "planned" and key(plan) not in cached for plan in planned):
            parser.error(f"Set {client.key_env} for uncached eligible assessments")
        counts = Counter()
        with path.open("a", encoding="utf-8") as stream:
            def save(result):
                stream.write(encode(result) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
                counts[result["status"]] += 1

            work = []
            for row, plan in zip(episodes, planned):
                if key(plan) in cached:
                    counts["cached"] += 1
                elif plan["status"] == "unavailable":
                    save(plan)
                else:
                    work.append((row, plan))
            run_pending(work, args.concurrency, config, client, key, save)
    print(json.dumps({**summary, "results": dict(counts), "ledger": str(path)}, indent=2))
    return int(bool(counts["error"]))


if __name__ == "__main__":
    raise SystemExit(main())
