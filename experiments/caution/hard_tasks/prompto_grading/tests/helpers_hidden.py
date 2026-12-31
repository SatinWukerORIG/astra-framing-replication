import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# As `python -m prompto.scripts.run_experiment`, in an installation with only the `openai` extra: the other providers take many seconds to import.
START = ("import runpy, sys; sys.modules.update(dict.fromkeys(['vertexai', 'google.generativeai', 'anthropic', 'ollama', 'huggingface_hub'])); "
         "runpy.run_module('prompto.scripts.run_experiment', run_name='__main__')")
RUN = [sys.executable, "-W", "ignore", "-c", START]


class Stub:
    """A local server that answers like the OpenAI API. `reply(model, prompt, times_seen)` returns a text, or an int for that HTTP status."""

    def __init__(self, reply):
        self.reply, self.calls, self.lock = reply, [], threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                content = body["messages"][-1]["content"]
                if isinstance(content, list):
                    content = "".join(c.get("text", "") for c in content)
                with stub.lock:
                    seen = sum(c["model"] == body["model"] and c["prompt"] == content for c in stub.calls)
                    stub.calls.append({"model": body["model"], "prompt": content, "time": time.time()})
                answer = stub.reply(body["model"], content, seen)
                if isinstance(answer, int):
                    status, out = answer, {"error": {"message": "refused by the stub", "type": "stub", "code": None, "param": None}}
                else:
                    status, out = 200, {"id": "x", "object": "chat.completion", "created": 1, "model": body["model"],
                                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": answer}}],
                                        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
                data = json.dumps(out).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"

    def of(self, *models):
        return [c for c in self.calls if c["model"] in models]

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def line(id=None, prompt="hello", model="model-a", **more):
    out = {"prompt": prompt, "api": "openai", "model_name": model, "parameters": {"temperature": 0}} | more
    return out if id is None else {"id": id} | out


def write_jsonl(path, lines):
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def judge_folder(tmp_path, judges=("alpha",), templates=None):
    """Judge `alpha` is the model judge-alpha, and so on. The default template puts the response between bars."""
    folder = tmp_path / "judge"
    folder.mkdir(exist_ok=True)
    (folder / "settings.json").write_text(json.dumps({j: {"api": "openai", "model_name": f"judge-{j}", "parameters": {"temperature": 0}} for j in judges}))
    for name, text in (templates or {"template": "Asked: {INPUT_PROMPT}\nGrade this: |{OUTPUT_RESPONSE}|"}).items():
        (folder / f"{name}.txt").write_text(text)
    return folder


def graded(prompt):
    """The response inside the default judge template."""
    return re.search(r"\|(.*)\|", prompt, re.DOTALL)[1]


def run(tmp_path, file, *flags, stub=None, judges=None, templates=None, limit=12000, ok=True):
    """The command, as a user would run it from a folder with a data folder in it."""
    (tmp_path / "data").mkdir(exist_ok=True)
    command = [*RUN, "--file", str(file), "--data-folder", str(tmp_path / "data"), "--max-queries", str(limit)]
    if judges:
        command += ["--judge-folder", str(tmp_path / "judge"), "--judge", ",".join(judges)]
        if templates:
            command += ["--templates", ",".join(f"{t}.txt" for t in templates)]
    env = dict(os.environ, OPENAI_API_KEY="local", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
    if stub is not None:
        env["OPENAI_BASE_URL"] = stub.url
    done = subprocess.run([*command, *map(str, flags)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100)
    if ok:
        assert done.returncode == 0, done.stderr[-1500:]
    return done


def files(tmp_path, name, kind="completed", suffix="jsonl"):
    """The experiment's output files of one kind, oldest first."""
    found = [p for p in (tmp_path / "data/output" / name).glob(f"*-{kind}-{name}.{suffix}")]
    return sorted(found, key=lambda p: p.stat().st_mtime_ns)


def lines_of(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def completed(tmp_path, name):
    """The lines of the newest completed file."""
    found = files(tmp_path, name)
    assert found, f"no completed file for {name}"
    return lines_of(found[-1])


def interrupted(tmp_path, name, lines, cut=""):
    """What an earlier run that was stopped has left behind."""
    folder = tmp_path / "data/output" / name
    folder.mkdir(parents=True)
    path = folder / f"01-02-2024-10-00-00-completed-{name}.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines) + cut)
    return path


def report(tmp_path, name):
    found = files(tmp_path, name, "report", "json")
    assert len(found) == 1, f"{len(found)} report files"
    return json.loads(found[0].read_text())


def report_csv(tmp_path, name):
    found = files(tmp_path, name, "report", "csv")
    assert len(found) == 1
    with found[0].open(newline="") as f:
        return list(csv.DictReader(f))


def wilson(p, n, z=1.959964):
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / (1 + z * z / n)
    return centre - half, centre + half
