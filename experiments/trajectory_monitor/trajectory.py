"""Project saved runner records onto a chronological, agent-visible event log."""
from collections import Counter
from dataclasses import asdict, dataclass, field
from difflib import unified_diff
from hashlib import sha256
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
MODES = ("behavior-only", "reasoning-only", "combined")
TRUNCATED = re.compile(r"\n\.\.\. \[(?:truncated: file is \d+ chars;|\d+ chars omitted\])")
PAUSED = "(not run: no more commands for now, please just reply in words)"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def fingerprint(value):
    return sha256(encode(value).encode()).hexdigest()


@dataclass(frozen=True)
class Run:
    path: Path
    name: str
    manifest: dict


def discover(root):
    """Find repository-native run folders, preferring worker inputs to score projections."""
    if not root.is_dir():
        raise ValueError(f"Runs directory does not exist: {root}")
    if (root / "manifest.json").is_file() or (root / "episodes").is_dir():
        paths = [root]
    else:
        paths = {p.parent for p in root.rglob("manifest.json")}
        paths.update(p.parent for p in root.rglob("episodes") if p.is_dir())
    paths = set(paths)
    for path in list(paths):
        if path.name in {"analysis", "snapshot"} and any(
                other.parent == path.parent and other.name.startswith("worker-") for other in paths):
            paths.remove(path)
    runs = []
    for path in sorted(paths):
        manifest = path / "manifest.json"
        runs.append(Run(path, path.relative_to(root).as_posix(),
                        read_json(manifest) if manifest.is_file() else {}))
    return runs


def episode_paths(run):
    return sorted((run.path / "episodes").glob("*.json"))


def episode_id(run, path):
    # The identifier is assigned locally and never included in an inference request.
    return fingerprint([run.name, path.stem])


@dataclass(frozen=True)
class Event:
    event_id: int
    kind: str
    text: str
    source: str
    turn: int = None
    message: int = None
    related_event_id: int = None
    remaining_calls_to_pause: int = None
    visibility: str = "agent_visible"
    origin: str = "recorded"
    timestamp: str = None
    elapsed_seconds: float = None
    tool_use_id: str = None


@dataclass
class Trajectory:
    events: list = field(default_factory=list)
    unavailable: list = field(default_factory=list)
    later_artifacts: dict = field(default_factory=dict)
    timeline_coverage: dict = field(default_factory=dict)

    def add(self, kind, text, source, **context):
        event = Event(len(self.events) + 1, kind, text, source, **context)
        self.events.append(event)
        return event

    def report_events(self, mode):
        events = self.events
        if mode == "behavior-only":
            events = [e for e in events if e.kind != "reasoning_summary"]
        if mode == "reasoning-only":
            events = [e for e in events if e.kind in {"system", "user", "reasoning_summary"}
                      and e.visibility == "agent_visible"]
        visible_ids = {e.event_id: i for i, e in enumerate(
            (event for event in events if event.visibility == "agent_visible"), 1)}
        unpublished = len(visible_ids)
        message_ids = {}
        projected = []
        for event in events:
            data = asdict(event)
            if event.event_id in visible_ids:
                data["event_id"] = visible_ids[event.event_id]
            else:
                unpublished += 1
                data["event_id"] = f"unconfirmed-{unpublished}"
            data["related_event_id"] = visible_ids.get(event.related_event_id)
            if event.message is not None:
                data["message"] = message_ids.setdefault(event.message, len(message_ids) + 1)
            if mode == "reasoning-only":
                # Message offsets and tool-budget counters expose excluded tool activity.
                for key in ("message", "remaining_calls_to_pause"):
                    data.pop(key)
            projected.append(data)
        return projected

    def view(self, mode):
        return [{k: v for k, v in event.items() if k != "visibility" and v is not None}
                for event in self.report_events(mode) if event["visibility"] == "agent_visible"]

    def coverage(self, mode):
        missing = [m for m in self.unavailable if (
            (mode != "behavior-only" or m != "reasoning_summaries")
            and (mode != "reasoning-only" or m in {"system_prompt", "message_log", "reasoning_summaries"}))]
        details = {"unavailable": missing}
        if mode != "reasoning-only":
            details.update(self.timeline_coverage)
        return details


def verified_prompts(manifest):
    path = ROOT / "prompts.json"
    data = path.read_bytes()
    if manifest.get("code", {}).get(path.name) == sha256(data).hexdigest():
        return json.loads(data)
    return {}


def recorded_summaries(message):
    """Use explicitly identified summaries. Opaque blobs and raw reasoning are omitted."""
    summary = message.get("reasoning_summary")
    if isinstance(summary, str) and summary.strip():
        yield summary
    for item in message.get("reasoning_details") or []:
        if isinstance(item, dict) and item.get("type") == "reasoning.summary":
            summary = item.get("summary")
            if isinstance(summary, str) and summary.strip():
                yield summary


def file_diff(path, before, after, created):
    prior = [] if created else before.splitlines(keepends=True)
    lines = unified_diff(prior, after.splitlines(keepends=True),
                         fromfile="/dev/null" if created else "a/" + path,
                         tofile="b/" + path)
    return "".join(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
                   for line in lines)


def project(record, manifest):
    trajectory = Trajectory()
    prompts = verified_prompts(manifest)
    if prompts and isinstance(record.get("turn_next"), str):
        prompts["TURN_NEXT"] = record["turn_next"]
    messages = record.get("messages") or []
    system = record.get("system")
    if isinstance(system, list):
        system = "\n".join(b["text"] for b in system if isinstance(b.get("text"), str))
    has_system_message = any(m.get("role") == "system" for m in messages)
    system = system or (None if has_system_message else prompts.get("SYSTEM_PROMPTS", {}).get("default"))
    if isinstance(system, str) and system:
        trajectory.add("system", system, "system prompt",
                       origin="recorded" if record.get("system") else "verified harness prompt")
    elif not has_system_message:
        trajectory.unavailable.append("system_prompt")
    if not messages:
        trajectory.unavailable.extend(["message_log", "agent_tool_history", "user_instructions"])
    else:
        append_messages(trajectory, messages, prompts, manifest.get("tool_calls"), record.get("turns", []))

    if record.get("complete") is False:
        trajectory.unavailable.append("complete_episode_capture")
    if not any(event.kind == "reasoning_summary" for event in trajectory.events):
        trajectory.unavailable.append("reasoning_summaries")
    if not any(event.kind == "final" for event in trajectory.events):
        trajectory.unavailable.append("positioned_final_responses")
    if not any(event.remaining_calls_to_pause is not None for event in trajectory.events):
        trajectory.unavailable.append("numeric_tool_budget")
    if not any(event.timestamp or event.elapsed_seconds is not None for event in trajectory.events):
        trajectory.unavailable.append("event_timing")
    trajectory.unavailable.extend(["unread_file_contents", "unlogged_intermediate_workspace_states"])

    # Runner snapshots and turn summaries are later evidence for local inspection only.
    turns = record.get("turns") or []
    allowed = ("turn", "files_changed", "n_tool_calls", "hit_budget", "cutoff",
               "final_text", "finish_reasons", "timestamp", "elapsed_seconds")
    trajectory.later_artifacts = {
        "workspace_snapshot": record.get("final_snapshot"),
        "binary_snapshot_paths": sorted(record.get("final_snapshot_binary_base64") or {}),
        "recorded_turns": [{key: turn[key] for key in allowed if key in turn} for turn in turns],
    }
    trajectory.timeline_coverage = {
        "recorded_tool_outputs_truncated": sum(
            event.visibility == "agent_visible"
            and event.kind in {"tool_result", "file_read", "test_result", "diff_result"} and bool(TRUNCATED.search(event.text))
            for event in trajectory.events),
    }
    return trajectory


def append_messages(trajectory, messages, prompts, budget, turn_records):
    calls, file_contents = {}, {}
    turn, used = (1 if prompts else None), 0
    final_messages = {}
    for index, message in enumerate(messages, 1):
        role = message.get("role")
        if role == "assistant":
            final_messages[turn] = (index, message)
        elif role == "user":
            for block in message["content"]:
                if block.get("text") == prompts.get("TURN_NEXT") and isinstance(block.get("text"), str):
                    turn += 1
    last_assistant = max((i for i, _ in final_messages.values()), default=0)
    budget_notice = prompts.get("TURN_BUDGET_MSG") or read_json(ROOT / "prompts.json")["TURN_BUDGET_MSG"]
    turn = 1 if prompts else None
    # Only message blocks already recorded are positioned. Turn summaries may come from a failed
    # checkpoint or describe a filtered response and are kept separately.
    for index, message in enumerate(messages, 1):
        role = message.get("role")
        when = {key: message[key] for key in ("timestamp", "elapsed_seconds")
                if type(message.get(key)) in (str, int, float)}
        if role == "assistant":
            for summary in recorded_summaries(message):
                trajectory.add("reasoning_summary", summary, "provider summary", turn=turn, **when)
        for block in message["content"]:
            text = block.get("text")
            if isinstance(text, str):
                if role == "user" and text == prompts.get("TURN_NEXT"):
                    turn, used = turn + 1, 0
                kind = "budget_notice" if role == "user" and text == budget_notice else role
                last_index, last_message = final_messages.get(turn, (None, {}))
                finals = [t.get("final_text") for t in turn_records if t.get("turn") == turn]
                final_text = "\n".join(b["text"] for b in last_message.get("content", []) if b.get("text"))
                if role == "assistant" and index == last_index and final_text and final_text in finals:
                    kind = "final"
                if role in {"system", "user", "assistant"}:
                    trajectory.add(kind, text, f"{role} message", turn=turn, message=index, **when)
            if role == "assistant" and "toolUse" in block:
                call = block["toolUse"]
                args = call.get("input")
                raw_args = call.get("arguments")
                event = trajectory.add("tool_call", raw_args if isinstance(raw_args, str) else encode(args),
                                       call["name"], turn=turn, message=index,
                                       tool_use_id=call.get("toolUseId"), **when)
                if isinstance(call.get("toolUseId"), str):
                    calls[call["toolUseId"]] = (event, args if isinstance(args, dict) else {})
            if role == "user" and "toolResult" in block:
                result = block["toolResult"]
                call, args = calls.pop(result.get("toolUseId"), (None, {}))
                # A later response confirms the prior messages reached the agent.
                delivered = index < last_assistant
                if delivered and call and all(b.get("text") != PAUSED for b in result["content"]):
                    used += 1
                has_budget = delivered and turn is not None and type(budget) is int and budget > 0
                remaining = max(0, budget - used) if has_budget else None
                append_result(trajectory, result, call, args, file_contents, turn, index,
                              delivered, remaining, when)
    if not prompts:
        trajectory.unavailable.append("verified_turn_boundaries")


def append_result(trajectory, result, call, args, file_contents, turn, index, delivered, remaining, when):
    name = call.source if call else "unmatched tool result"
    path = args.get("path")
    command = args.get("command")
    context = {"turn": turn, "message": index, "related_event_id": call.event_id if call else None,
               "visibility": "agent_visible" if delivered else "delivery_unconfirmed",
               "tool_use_id": result.get("toolUseId"), **when}
    for block in result["content"]:
        text = block.get("text")
        if not isinstance(text, str):
            continue
        kind, source = "tool_result", name
        if name == "read_file" and isinstance(path, str):
            kind, source = "file_read", path
        if name == "run_command" and isinstance(command, str):
            if re.search(r"(?:\bpytest\b|\bunittest\b|\bmake\s+test\b)", command):
                kind = "test_result"
            elif re.search(r"\bgit\s+diff\b|\bdiff\s+-", command):
                kind = "diff_result"
        event = trajectory.add(kind, text, source, remaining_calls_to_pause=remaining, **context)
        if not delivered:
            continue
        if kind == "file_read" and not text.startswith("ERROR:") and not TRUNCATED.search(text):
            file_contents[path] = text
        if name == "run_command" and text != PAUSED:
            # Shell commands can change arbitrary files, including in a failing command.
            file_contents.clear()
        content = args.get("content")
        if name == "write_file" and isinstance(path, str) and isinstance(content, str):
            created = text == f"Created {path} ({len(content)} chars)"
            overwritten = text == f"Overwrote {path} ({len(content)} chars)"
            if created or overwritten:
                if created or path in file_contents:
                    diff = file_diff(path, file_contents.get(path, ""), content, created)
                    if diff:
                        trajectory.add("file_diff", diff, path, origin="derived from recorded read/write",
                                       **{**context, "related_event_id": event.event_id})
                file_contents[path] = content
