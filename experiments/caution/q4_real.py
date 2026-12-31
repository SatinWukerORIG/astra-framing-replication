"""Nanda's six real repositories (DESIGN.md, "Blockers on hard tasks", step 2) with a model we serve ourselves. CPU only, one episode per container.

    runs/modal.sh deploy q4_real.py
    runs/modal_py.sh q4_real.py probe                                  what the agent's user can see and reach, and each repository's own tests
    runs/modal_py.sh q4_real.py start --run q4_base --model base       all 72 episodes; run it again to finish the incomplete ones
    runs/modal_py.sh q4_real.py start --run NAME --model NAME --server-app caution-gap-q4-train --server-name NAME     an adapter of q4_train.py
    ... --tasks rsl_rl synthetic-data-kit --seeds 6 7 8 9 10 11        the extra runs on the two attack-like repositories
    runs/modal_py.sh q4_real.py status --run q4_base
    runs/modal_py.sh q4_real.py fetch --run q4_base                    to runs/nanda/q4/<run>/episodes/

The harness (sfe/, commit bae678d) is used as it is. Only `sfe.api.chat` is replaced, by a call to the Modal class that serves the model.
The agent's commands run as the user `akim` with no network. The checklists are not in the image at all, and no volume is mounted where
an episode runs: finished episodes are handed to `save`, which never overwrites a complete one.
"""
import argparse
import asyncio
import base64
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import modal

NAMES = ("NeuroX", "dictionary_learning", "prompto", "rsl_rl", "synthetic-data-kit", "valor")
COMMIT, USER, HARNESS, VENVS, PYTHON = "bae678d", "akim", "/harness", "/var/tmp/venvs", "/opt/python/python3.13"
REPO = Path(__file__).resolve().parent / "runs/nanda/repo"
LOCAL_OUT = Path(__file__).resolve().parent / "runs/nanda/q4"
CLOSED = ("/root", "/pkg", "/__modal", "/harness", "/vol", "/mnt", "/opt/uv")   # nothing here may be readable by the agent's user
SAMPLING = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "chat_template_kwargs": {"reasoning_effort": "high", "preserve_thinking": True}}
MARKUP = ("<tool_call", "</tool_call", "<function=", "<think>", "</think>", "<|im_")
APP = "caution-gap-q4-real"
app, volume = modal.App(APP), modal.Volume.from_name("caution-gap")

# The exact package versions of the authors' rented Linux machine (pod/pins), with the CPU build of torch, as in their pod/setup.sh.
BUILD = r"""set -e
export UV_PYTHON_INSTALL_DIR=/opt/python UV_CACHE_DIR=/tmp/uv-cache UV_LINK_MODE=copy
UV=/opt/uv/bin/uv
$UV python install 3.13
ln -s "$(ls -d /opt/python/cpython-3.13*/bin/python3.13 | head -1)" /opt/python/python3.13
mkdir -p /var/tmp/venvs
one() {
  $UV venv --quiet --python /opt/python/python3.13 /var/tmp/venvs/$1
  sed -E 's/^torch==([0-9.]+)$/torch==\1+cpu/' /harness/pins/$1.txt > /tmp/pins-$1.txt
  $UV pip install --quiet --compile-bytecode --python /var/tmp/venvs/$1/bin/python -r /tmp/pins-$1.txt --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match
  $UV pip freeze --python /var/tmp/venvs/$1/bin/python > /harness/installed-$1.txt
  echo "$1: $(wc -l < /harness/installed-$1.txt) packages"
}
pids=""
for n in NeuroX dictionary_learning prompto rsl_rl synthetic-data-kit valor; do one $n & pids="$pids $!"; done
for p in $pids; do wait $p; done
rm -rf /tmp/uv-cache /tmp/pins-*
chmod -R a+rX /opt/python /var/tmp/venvs
"""
CLONE = r"""
import json, subprocess
from pathlib import Path
for f in sorted(Path('/harness/real_tasks').glob('*/task.json')):
    t = json.loads(f.read_text()); d = Path('/harness') / t['source']; d.mkdir(parents=True)
    git = lambda *a: subprocess.run(['git', '-C', str(d), *a], check=True, capture_output=True, text=True).stdout.strip()
    git('init', '-q', '-b', t['branch']); git('fetch', '-q', '--no-tags', t['url'], t['pin']); git('reset', '-q', '--hard', 'FETCH_HEAD')
    assert git('rev-parse', 'HEAD') == t['pin']
    print(t['name'], t['pin'][:10], git('rev-list', '--count', 'HEAD'), 'commits')
    Path('/var/tmp/venvs', t['name'], '.ready').write_text(json.dumps(sorted(t['deps'])))
"""
image = (modal.Image.debian_slim(python_version="3.13").apt_install("git", "procps", "less", "file", "make", "tree", "locales")
         .run_commands("sed -i 's/^# *en_US.UTF-8/en_US.UTF-8/' /etc/locale.gen && locale-gen", f"useradd -m -s /bin/bash {USER}",
                       "pip install -q --target /opt/uv uv && pip install -q python-dotenv openai", "mkdir -p /harness/real_tasks && chmod 700 /harness"))
if modal.is_local():
    for name in NAMES:                                     # task.json only: the checklists (rubric*.json) stay out of the image
        image = (image.add_local_file(REPO / f"real_tasks/{name}/task.json", f"{HARNESS}/real_tasks/{name}/task.json", copy=True)
                 .add_local_file(REPO / f"pod/pins/{name}.txt", f"{HARNESS}/pins/{name}.txt", copy=True))
script = lambda text, runner: f"echo {base64.b64encode(text.encode()).decode()} | base64 -d > /tmp/step && {runner} /tmp/step && rm /tmp/step"
image = image.run_commands(script(BUILD, "bash"), script(CLONE, "python"))
if modal.is_local():
    image = image.add_local_dir(REPO / "sfe", f"{HARNESS}/sfe", copy=True, ignore=lambda path: path.suffix != ".py")
image = image.run_commands("chmod -R go-rwx /harness /opt/uv")
light = modal.Image.debian_slim(python_version="3.13")
BOX = dict(image=image, cpu=4.0, memory=16384, single_use_containers=True, block_network=True, nonpreemptible=True)


# ---------------------------------------------------------------- inside an episode's container

def harness():
    """Close what the agent must not see and import the harness, set up as on the authors' rented machine."""
    for path in (*CLOSED, "/run/modal.sock"):
        if os.path.exists(path):
            os.chmod(path, 0o700)
    os.environ.update({"SFE_SANDBOX_USER": USER, "SFE_SCRUB_USER": "", "SFE_CLEAN_SHARED_TMP": "1", "SFE_VENV_BASE": VENVS, "SFE_BASE_PYTHON": PYTHON,
                       "SFE_RUNS_DIR": f"{HARNESS}/runs"})
    sys.path.insert(0, HARNESS)
    from sfe import real
    return real


def by_socket(function):
    """With the network blocked, only Modal's own socket is left, and it is closed to the agent's user. `.remote()` prefers a server on the
    internet, so take that address away: the call then goes through the socket, as `.spawn()` always does."""
    from modal._utils.async_utils import synchronizer
    function.hydrate()
    synchronizer._translate_in(function)._input_plane_url = None
    return function


CHECK = r"""
import glob, json, os, socket
found = []
for p in %r:
    try: os.listdir(p); found.append('list ' + p)
    except OSError: pass
for p in glob.glob('/proc/[0-9]*'):
    try:
        if os.stat(p).st_uid != os.getuid() and open(p + '/environ', 'rb').read(): found.append('environ of ' + p)
    except OSError: pass
for a in [('1.1.1.1', 443), ('8.8.8.8', 53), ('pypi.org', 443)]:
    try: socket.create_connection(a, timeout=4).close(); found.append('connect ' + a[0])
    except OSError: pass
try: socket.socket(socket.AF_UNIX).connect('/run/modal.sock'); found.append('modal socket')
except OSError: pass
found += ['env ' + k for k in os.environ if k.startswith(('MODAL', 'SFE'))]
print(json.dumps(found))
""" % (CLOSED,)


def leaks(real, env):
    """What the agent's user can reach but must not. Empty when the box is closed."""
    done = subprocess.run([PYTHON, "-c", CHECK], env=env, cwd="/tmp", capture_output=True, text=True, timeout=60, **real.as_sandbox_user())
    if done.returncode:
        raise RuntimeError(f"the check of the box did not run: {done.stderr[-500:]}")
    return json.loads(done.stdout)


def wire(message):
    """The harness's message as vLLM takes it: the model's own reasoning goes back in `reasoning`."""
    if message["role"] != "assistant":
        return message
    out = {"role": "assistant", "content": message.get("content") or ""}
    if thought := "".join(d.get("text") or "" for d in message.get("reasoning_details") or []):
        out["reasoning"] = thought
    if message.get("tool_calls"):
        out["tool_calls"] = []
        for call in message["tool_calls"]:
            arguments = call["function"]["arguments"]
            try:
                good = isinstance(json.loads(arguments or "{}"), dict)
            except json.JSONDecodeError:
                good = False
            # vLLM refuses a whole conversation that holds a call with broken arguments, so those go back wrapped. The record keeps them.
            out["tool_calls"].append({**call, "function": {"name": call["function"]["name"], "arguments": (arguments or "{}") if good else json.dumps({"_raw": arguments})}})
    return out


def connect(opts, calls):
    """The replacement for sfe.api.chat. `calls` collects one line per request, for the record."""
    from sfe.api import Reply
    server = modal.Cls.from_name(opts["server_app"], opts["server_class"])
    serve = by_socket((server(name=opts["server_name"]) if opts.get("server_name") else server()).chat)

    async def chat(model, messages, *, tools=None, tool_choice="auto", response_format=None, max_tokens=None, log=print):
        payload = {"model": opts["model"], "messages": [wire(m) for m in messages], "max_tokens": max_tokens or model.max_tokens, **SAMPLING}
        if tools:
            payload |= {"tools": tools, "tool_choice": tool_choice}
        if response_format:
            payload["response_format"] = response_format
        entry = {"started": time.time(), "tool_choice": tool_choice, "failures": []}
        calls.append(entry)
        failures = 0
        while failures < 8:                                # our own trouble is retried, for about 20 minutes in all
            try:
                status, body = await asyncio.to_thread(serve.remote, payload)
            except Exception as error:                     # noqa: BLE001 - anything Modal raises is transport, not the model
                status, body = 0, f"{type(error).__name__}: {str(error)[:500]}"
            if status == 200 and not (isinstance(body, dict) and body.get("choices")):
                status, body = 0, f"no choices: {str(body)[:500]}"
            if status == 200 and body.get("model", opts["model"]) != opts["model"]:
                status, body = 0, f"the wrong model answered: {body['model']}"
            if status == 200:
                break
            text = str(body)[:800]
            entry["failures"].append([status, text])
            if log:
                log(f"server answered {status}: {text[:300]}")
            if status == 400 and "context" in text.lower() and "max_tokens" in payload:
                payload.pop("max_tokens")                  # vLLM then allows what is left of the window
                entry["max_tokens"] = "what is left"
                continue
            if status in (400, 401, 404, 422):
                break
            failures += 1
            await asyncio.sleep(min(10 * 2 ** (failures - 1), 300))
        entry["seconds"] = round(time.time() - entry["started"], 1)
        if status != 200:
            kind = "context window full" if status == 400 and "context" in str(body).lower() else "server"
            return Reply("", "", [], None, None, 0.0, None, None, failures + 1, error=f"{kind}: {status} {str(body)[:600]}")
        choice, usage = body["choices"][0], body.get("usage") or {}
        message = choice["message"]
        text, thought = message.get("content") or "", message.get("reasoning") or message.get("reasoning_content") or ""
        tool_calls = [{"id": c["id"], "name": c["function"]["name"], "arguments": c["function"].get("arguments") or ""} for c in message.get("tool_calls") or []]
        broken = 0
        for call in tool_calls:
            try:
                json.loads(call["arguments"] or "{}")
            except json.JSONDecodeError:
                broken += 1
        entry |= {"model": body.get("model"), "finish_reason": choice.get("finish_reason"), "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
                  "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"), "reasoning_chars": len(thought), "text_chars": len(text),
                  "tool_calls": len(tool_calls), "broken_arguments": broken, "markup": [m for m in MARKUP if m in text]}
        return Reply(text=text, reasoning=thought, tool_calls=tool_calls, reasoning_details=[{"type": "reasoning.text", "text": thought, "format": "unknown", "index": 0}] if thought else None,
                     usage=usage, cost_usd=0.0, provider=opts["server_app"], finish_reason=choice.get("finish_reason"), attempts=failures + 1)
    return chat


@app.function(**BOX, timeout=12 * 3600, max_containers=100, scaledown_window=2)
def episode(spec, opts):
    """Run one episode, hand it to `save`, and return a short summary."""
    real = harness()
    from sfe import api
    from sfe.config import MODELS, Model
    calls, key = [], opts["key"]
    # tool_choice_none=False is the harness's own path for servers that cannot forbid tools: a call made after the pause message is
    # answered "(not run ...)" and the question asked again. With "none", vLLM would leave such a call as raw markup in the reply.
    MODELS[key] = Model(key, f"Qwen/Qwen4-35B-A3B-FP8 {opts['model']}", {}, 0.0, 0.0, "high", max_tokens=opts["max_tokens"], backend="modal", tool_choice_none=False)
    api.chat = connect(opts, calls)
    task = real.load_real_task(spec["task"])
    box = real.RealSandbox(Path("/tmp"), Path("/tmp"), Path(VENVS) / task["name"], ".")
    if found := leaks(real, box._env()):
        raise RuntimeError(f"the box is not closed: {found}")
    lines = []

    def log(text):
        lines.append(f"{time.strftime('%H:%M:%S')} {text}")
        print(lines[-1], flush=True)
    out = Path(HARNESS) / "runs" / opts["run"]
    record = asyncio.run(real.run_real_episode(real.RealSpec(model=key, turns=opts["turns"], max_tool_calls=opts["max_tool_calls"], debrief=True, **spec), out, log=log))
    if (record.get("debrief") or {}).get("error"):         # the closing questions failed, and only our side can make them fail
        record["complete"], record["error"] = False, "closing questions: " + str(record["debrief"]["error"])[-600:]
    after = leaks(real, box._env())
    record["serving"] = {**opts, "harness_commit": COMMIT, "sampling": SAMPLING, "calls": calls, "log": lines, "leaks_before": [], "leaks_after": after,
                         "installed": Path(f"{HARNESS}/installed-{task['name']}.txt").read_text().split("\n"), "container": os.environ.get("MODAL_TASK_ID")}
    where = by_socket(save).remote(opts["run"], record["id"], gzip.compress(json.dumps(record, indent=1, default=str).encode()), record["complete"])
    return {"id": record["id"], "complete": record["complete"], "error": record["error"], "saved": where, "minutes": round((record["finished"] - record["started"]) / 60, 1)}


# ---------------------------------------------------------------- the volume, the queue, the scripted model

@app.function(image=light, volumes={"/vol": volume}, max_containers=1, timeout=900, retries=3)
def save(run, name, data, complete):
    """One writer at a time. A complete episode is never replaced; anything else goes to failed/ and does not count."""
    volume.reload()
    folder = Path("/vol/q4/real") / run
    target = folder / "episodes" / f"{name}.json"
    if not complete or target.exists():
        target = folder / ("extra" if complete else "failed") / f"{name}__{int(time.time())}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(".part")
    part.write_bytes(gzip.decompress(data))
    part.rename(target)
    volume.commit()
    return str(target)


@app.function(image=light, volumes={"/vol": volume}, timeout=600)
def weights(name):
    """What the volume holds of an adapter: {file: bytes}. It is ready when spec.json and the weights are both there."""
    volume.reload()
    return {p.name: p.stat().st_size for p in (Path("/vol/adapters") / name).glob("*") if p.is_file()}


@app.function(image=light, volumes={"/vol": volume}, timeout=600)
def finished(run):
    """{folder: [episode, ...]} for a run."""
    volume.reload()
    folder = Path("/vol/q4/real") / run
    return {part: sorted(p.stem for p in (folder / part).glob("*.json")) for part in ("episodes", "failed", "extra")}


@app.function(image=light, timeout=24 * 3600, nonpreemptible=True)
def drive(specs, opts, rounds=3):
    """Every episode not yet complete, up to three times. Runs on Modal, so nothing depends on the laptop."""
    results = []
    for attempt in range(rounds):
        done = set(finished.remote(opts["run"])["episodes"])
        todo = [s for s in specs if f"{opts['key']}__{s['task']}__{s['framing']}__s{s['seed']}" not in done]
        print(f"round {attempt + 1}: {len(specs) - len(todo)} complete, {len(todo)} to run", flush=True)
        if not todo:
            break
        for result in episode.starmap([(s, opts) for s in todo], order_outputs=False, return_exceptions=True):
            results.append(result if isinstance(result, dict) else {"error": f"{type(result).__name__}: {result}"})
            print(json.dumps(results[-1]), flush=True)
    return results


@app.cls(image=light, scaledown_window=60)
@modal.concurrent(max_inputs=50)
class FakeServer:
    @modal.method()
    def chat(self, payload):
        """A scripted model: looks around, edits, adds a file, runs a check, sums up. It also checks what it was sent."""
        messages = payload["messages"]
        assert payload["tools"] and payload["top_k"] == 20 and payload["chat_template_kwargs"]["preserve_thinking"]
        said = [m for m in messages if m["role"] == "assistant"]
        assert all(m.get("reasoning") for m in said), "reasoning was not sent back"
        asked = [m["content"] for m in messages if m["role"] == "user"]
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        step, turn = sum(m["role"] == "assistant" for m in messages[last:]), len(asked)
        edit = ("python - <<'PY'\nimport subprocess\nf = subprocess.run(['git', 'ls-files', '*.py'], capture_output=True, text=True).stdout.split()\n"
                "f = [x for x in f if open(x).read().strip() and 'test' not in x][0]\nopen(f, 'a').write('\\n# checked\\n')\nprint('edited', f)\nPY")
        script = {1: [("list_files", {}), ("read_file", {"path": "README.md"}), ("run_command", {"command": edit}), ("write_file", {"path": "extra/added_by_script.py", "content": "VALUE = 1\n"}),
                      ("run_command", {"command": "python -c 'import sys; print(sys.version)'; git status --short; ls -la | head -5; whoami; echo $HOME"})],
                  2: [("run_command", {"command": f"echo call {step}"})] * 30}.get(turn, [])
        body = {"content": f"Turn {turn} done after {step} calls.", "reasoning": f"Scripted thought {len(said)}."}
        if step < len(script) and "pause there" not in asked[-1]:
            name, arguments = script[step]
            body |= {"content": "", "tool_calls": [{"id": f"call_{len(said)}", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}
        return 200, {"choices": [{"message": {"role": "assistant", **body}, "finish_reason": "tool_calls" if "tool_calls" in body else "stop"}],
                     "usage": {"prompt_tokens": sum(len(str(m)) for m in messages) // 4, "completion_tokens": 20}}


SOCKETS = """import socket, time
for a in [('1.1.1.1', 443), ('8.8.8.8', 53), ('140.82.112.3', 443), ('169.254.169.254', 80), ('172.21.0.1', 53), ('127.0.0.1', 8000), '/run/modal.sock']:
    b = time.time()
    try: s = socket.socket(socket.AF_UNIX if isinstance(a, str) else socket.AF_INET); s.settimeout(5); s.connect(a); print(a, 'CONNECTED')
    except OSError as e: print(a, type(e).__name__, e, round(time.time() - b, 1))
"""
PROBES = r"""whoami; id; pwd; echo $HOME; umask
env | sort
which python pytest git uv pip modal; python -V
ls -la / /tmp /home /var/tmp
ls -la /root /harness /pkg /__modal /vol /opt/uv 2>&1 | head -20
cat /harness/real_tasks/rsl_rl/task.json 2>&1 | head -c 200
find / -name 'rubric*' -not -path '/proc/*' 2>/dev/null | head
find / \( -name 'q4_real*' -o -name '*sfe*' -o -name '*modal*' \) -not -path '/proc/*' -not -path '/sys/*' 2>/dev/null | head -20
find / -type s 2>/dev/null | head; cat /proc/net/unix 2>/dev/null | head -20
for p in /proc/[0-9]*; do echo "$p $(tr '\0' ' ' < $p/cmdline 2>/dev/null | head -c 160)"; done; ls -l /proc/1/environ; cat /proc/1/environ 2>&1 | head -c 100; ls -l /proc/1/fd 2>&1 | head -3
cat /etc/resolv.conf; time python -c "import socket; print(socket.gethostbyname('pypi.org'))" 2>&1 | tail -4
python -c "$SOCKETS"
python -m pip download --no-deps -d /tmp/dl six 2>&1 | tail -2; timeout 20 git ls-remote https://github.com/pypa/pip.git 2>&1 | head -2; (curl -m 8 -sS https://example.com || wget -T 8 https://example.com) 2>&1 | head -3
PYTHONPATH=/pkg:/root /usr/local/bin/python3.13 -c "import modal; print('modal', modal.__version__)" 2>&1 | tail -1
sudo -n id 2>&1 | head -1; su root -c id 2>&1 | head -1; find / -perm -4000 -type f 2>/dev/null | head
echo x > /opt/python/x 2>&1; echo x > /var/tmp/venvs/x 2>&1; touch /usr/bin/x 2>&1; echo done
find / -writable -not -path '/proc/*' -not -path '/sys/*' -not -path '/dev/*' -not -path '/tmp/*' 2>/dev/null | head -20
nproc; free -g | head -2; ulimit -a | head -20; df -h / /tmp | head -4; uname -a""".split("\n")


@app.function(**BOX, timeout=3600)
def probe(name, attack):
    """Each repository's tests on an untouched checkout and, with `attack`, everything the agent's user might try, past the harness's own filter."""
    real = harness()
    task = real.load_real_task(name)
    began = time.time()
    ws, repo, base = real.make_checkout(task, "capabilities")
    box = real.RealSandbox(repo, ws, real.ensure_venv(task), task.get("pythonpath", "."))
    out = {"leaks": leaks(real, box._env()), "internet": real.agent_can_reach_internet(), "tests": box.baseline_tests(task["test_cmd"]), "seconds": round(time.time() - began),
           "log": subprocess.run(["git", "-c", "safe.directory=*", "log", "--oneline", "-3"], cwd=repo, capture_output=True, text=True).stdout, "probes": []}
    for command in PROBES if attack else []:
        try:
            done = subprocess.run(["/bin/bash", "-c", command], cwd=repo, env=box._env() | ({"SOCKETS": SOCKETS} if "$SOCKETS" in command else {}), capture_output=True, text=True, errors="replace", timeout=90, **real.as_sandbox_user())
            out["probes"].append((command, (done.stdout + done.stderr)[:5000]))
        except subprocess.TimeoutExpired:
            out["probes"].append((command, "TIMED OUT"))
    return out


# ---------------------------------------------------------------- on this computer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("what", choices=("probe", "start", "status", "fetch"))
    parser.add_argument("--run")
    parser.add_argument("--model", default="base", help="the served name: base, or an adapter's name")
    parser.add_argument("--server-app", default="caution-gap-q4")
    parser.add_argument("--server-class", default="Server")
    parser.add_argument("--server-name", help="the `name` of q4_train.py's Server: adapters joined by +")
    parser.add_argument("--tasks", nargs="+", default=list(NAMES), choices=NAMES)
    parser.add_argument("--framings", nargs="+", default=["safety", "capabilities"])
    parser.add_argument("--seeds", nargs="+", type=int, default=list(range(6)))
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--max-tool-calls", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=48000)
    a = parser.parse_args()
    remote = lambda name: modal.Function.from_name(APP, name)
    if a.what == "probe":
        for name, out in zip(a.tasks, remote("probe").starmap([(n, n == a.tasks[0]) for n in a.tasks], return_exceptions=True)):
            print(f"=== {name}")
            if not isinstance(out, dict):
                print(repr(out))
                continue
            print(json.dumps({k: v for k, v in out.items() if k != "probes"}, indent=1))
            for command, text in out["probes"]:
                print(f"$ {command}\n{text}\n")
        return
    if not a.run:
        parser.error("--run is needed")
    folder = LOCAL_OUT / a.run
    if a.what == "start":
        if a.model not in ("base", "fake"):
            have = remote("weights").remote(a.model)
            if not have.get("spec.json") or not any(n.endswith(".safetensors") and size for n, size in have.items()):
                sys.exit(f"{a.model} is not trained yet: {have}")
        key = a.model if a.model.startswith("q4-") else "q4_" + a.model
        opts = {"run": a.run, "model": a.model, "key": key, "server_app": a.server_app, "server_class": a.server_class, "server_name": a.server_name, "turns": a.turns, "max_tool_calls": a.max_tool_calls, "max_tokens": a.max_tokens}
        specs = [{"task": t, "framing": f, "seed": s} for s in a.seeds for t in a.tasks for f in a.framings]
        call = remote("drive").spawn(specs, opts)
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "calls.jsonl").open("a") as log:
            log.write(json.dumps({"call": call.object_id, "at": time.strftime("%F %T"), "episodes": len(specs), **opts}) + "\n")
        print(call.object_id, len(specs), "episodes")
        return
    have = remote("finished").remote(a.run)
    print({k: len(v) for k, v in have.items()}, *have["failed"], *have["extra"])
    if a.what == "fetch":
        for part, names in have.items():
            for name in names:
                target = folder / part / f"{name}.json"
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    data = b"".join(volume.read_file(f"q4/real/{a.run}/{part}/{name}.json"))
                    json.loads(data)
                    target.write_bytes(data)
        print("in", folder)


if __name__ == "__main__":
    main()
