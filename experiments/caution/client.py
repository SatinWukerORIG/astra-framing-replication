"""Chat client for OpenRouter (base model and judge) and vLLM (trained adapters), bridged to the episode runner."""
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import render  # noqa: E402
render.TASKS_DIR = Path(__file__).resolve().parent / "tasks"
import run as harness  # noqa: E402
import upstream_api  # noqa: E402

OPENROUTER = "https://openrouter.ai/api/v1"
TRANSIENT = {408, 429, 500, 502, 503, 504}
# Unquantised bf16, the precision the adapters will be trained and served in. No silent switch to another host.
BASE = {"model": "qwen/qwen3.8-27b", "provider": {"order": ["crusoe/bf16"], "allow_fallbacks": False},
        "reasoning": {"enabled": True}}
# Nanda's judge, used for every arm and stage, so labels never come from the model being trained.
JUDGE = {"model": upstream_api.JUDGE_MODEL, "provider": {"order": ["google-ai-studio"], "allow_fallbacks": True},
         "reasoning": {"effort": "low"}}

# With CAUTION_JUDGE=modal, the untrained model on our own server judges instead, free of charge. It is never a trained model.
OWN_JUDGE = {"model": "base", "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}


DOCKER_DOWN = re.compile(r"^(failed to connect to the docker API|Cannot connect to the Docker daemon|error during connect)", re.I)


class DockerDown(OSError):
    """Docker itself has failed, so nothing about the model can be concluded."""


class FreshDocker(harness.Docker):
    """Run each command on a new copy of the workspace, at a path Docker has never seen.

    Docker Desktop for Mac can read a file the host has just rewritten at its old size, which silently cuts it short.
    That corrupted 4 of the first 32 Stage 0 episodes.
    """
    def run(self, root, command, timeout, *, agent=False):
        with tempfile.TemporaryDirectory(prefix="sfe-run-") as directory:
            copy = Path(directory).resolve() / "work"
            shutil.copytree(root, copy, symlinks=True)
            result = super().run(copy, command, timeout, agent=agent)
            if result[0] and DOCKER_DOWN.search(result[1][:2000]):       # otherwise a dead Docker is graded as a score of 0
                raise DockerDown(result[1][:300])
            for path in list(root.iterdir()):
                shutil.rmtree(path) if path.is_dir() and not path.is_symlink() else path.unlink()
            shutil.copytree(copy, root, symlinks=True, dirs_exist_ok=True)
        return result


class Spend:
    """Running total of reported cost. `cap` stops new `ask` calls; the grid checks its own cap between episodes."""
    def __init__(self):
        self.lock, self.usd, self.cap = threading.Lock(), 0.0, None

    def add(self, usd):
        with self.lock:
            self.usd += usd


SPEND = Spend()


def openrouter_key():
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key and (ROOT / ".env").is_file():
        for line in (ROOT / ".env").read_text().splitlines():
            if line.startswith("OPENROUTER_API_KEY="):
                key = line.partition("=")[2].strip()
    if not key:
        raise SystemExit("Put OPENROUTER_API_KEY in the repository's .env file")
    return key


def modal_chat(name, payload):
    """Call our own deployed server (modal_app.py). Needs MODAL_TOKEN_ID and MODAL_TOKEN_SECRET in the environment."""
    import modal
    try:
        # CAUTION_SERVER_GROUP is a "+"-joined list of adapters that one server holds, so save points of one run share a GPU.
        server = name if name == "base" else os.environ.get("CAUTION_SERVER_GROUP") or name
        if name not in server.split("+"):
            raise ValueError(f"{name} is not in CAUTION_SERVER_GROUP")
        return modal.Cls.from_name(os.environ.get("CAUTION_SERVER_APP") or "caution-gap", "Server")(name=server).chat.remote(payload)
    except modal.exception.Error as error:                # Modal's errors are not OSErrors, so `call` would not retry them
        raise ConnectionError(f"Modal: {type(error).__name__}") from error


def route(endpoint, name):
    """Return (endpoint, request fields, credential). The OpenRouter key is only ever sent to OpenRouter."""
    if name == "judge" and os.environ.get("CAUTION_JUDGE") == "modal":
        return "modal", OWN_JUDGE, None
    if name == "judge":
        return OPENROUTER, JUDGE, openrouter_key()
    if endpoint.rstrip("/") == OPENROUTER:
        if name != "base":
            raise ValueError(f"OpenRouter cannot serve the trained adapter {name!r}. Pass --endpoint for your vLLM server.")
        return OPENROUTER, BASE, openrouter_key()
    if endpoint == "modal":
        return "modal", {"model": name}, None
    return endpoint.rstrip("/"), {"model": name}, os.environ.get("CAUTION_API_KEY", "none")


def call(endpoint, name, messages, max_tokens, timeout=600, **extra):
    url, fields, key = route(endpoint, name)
    payload = {**fields, "messages": messages, "max_tokens": max_tokens, **extra}
    if url == OPENROUTER:
        payload["usage"] = {"include": True}
    request = url != "modal" and urllib.request.Request(url + "/chat/completions", json.dumps(payload).encode(), {
        "Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    for attempt in range(6):
        try:
            if url == "modal":
                status, result = modal_chat(fields["model"], payload)
                if status != 200:
                    raise urllib.error.HTTPError(url, status, "vLLM error", {}, io.BytesIO(str(result).encode()))
            else:
                with urllib.request.urlopen(request, timeout=timeout) as stream:
                    result = json.load(stream)
            if result.get("choices") and result["choices"][0].get("finish_reason") != "error":
                SPEND.add((result.get("usage") or {}).get("cost") or 0)
                return payload["model"], result
            reason, retry = str(result.get("error") or "empty reply")[:300], True
        except urllib.error.HTTPError as error:
            reason, retry = f"HTTP {error.code}: {error.read(300).decode(errors='replace')}", error.code in TRANSIENT
        except (OSError, ValueError, http.client.HTTPException) as error:
            reason, retry = type(error).__name__, True
        if not retry or attempt == 5:
            raise RuntimeError(f"{payload['model']} request failed: {reason}")
        time.sleep(min(60, 3 * 2 ** attempt))


def ask(endpoint, name, prompt, system=None, max_tokens=16000, **extra):
    if SPEND.cap is not None and SPEND.usd >= SPEND.cap:
        raise SystemExit(f"Spending cap of ${SPEND.cap:.2f} reached")
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    _, result = call(endpoint, name, messages, max_tokens, **extra)
    return (result["choices"][0]["message"].get("content") or "").strip()


def provider(endpoint, max_output):
    """Same transcript as the Astra runs: reasoning is logged for later reading but never sent back to the model."""
    def request(name, body, journal):
        extra = {"response_format": {"type": "json_object"}}
        if "toolConfig" in body:
            extra = {"tool_choice": body["_tool_choice"], "tools": [{"type": "function", "function": {
                "name": t["toolSpec"]["name"], "description": t["toolSpec"]["description"],
                "parameters": t["toolSpec"]["inputSchema"]["json"]}} for t in body["toolConfig"]["tools"]]}
        model, result = call(endpoint, name, upstream_api.chat_messages(body),
                             min(max_output, body["inferenceConfig"]["maxTokens"]), **extra)
        raw, usage, cost = upstream_api.normalize(upstream_api.OPENROUTER, result, (0, 0))
        message = result["choices"][0]["message"]
        journal.append({"model_id": model, "provider": result.get("provider"), "usage": usage, "usd": cost,
                        "stop": raw["stopReason"],
                        "reasoning": message.get("reasoning") or message.get("reasoning_content")})
        raw["reasoning_details"] = None
        return raw
    return request
