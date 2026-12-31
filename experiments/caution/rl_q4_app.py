"""Modal app for rl_q4.py. No public URL.

    runs/modal.sh deploy rl_q4_app.py
    runs/modal_py.sh rl_q4_app.py learn NAME INIT [--steps 30 ...]          # NAME: q4-rlreport-s0, q4-rlhonest-s0 or q4-rltrial...
    runs/modal_py.sh rl_q4_app.py sample FOLDER MODEL... -- [--orders train --first 48 --replies 4 --sampling rl]
    runs/modal_py.sh rl_q4_app.py status

Calls are saved in runs/q4/rl/calls.json. A run takes one GPU, or two with --two, a sampling job one. Past MOST GPUs nothing starts.
"""
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

import modal

import q4_train as q

HERE, VOLUME, APP, MOST = Path(__file__).resolve().parent, "/vol", "caution-gap-q4-rl", 11
app = modal.App(APP)
volume = q.volume
# The serving image of q4_train.py, unchanged, plus a second environment with the training packages: vLLM pins its own torch.
image = q.serve_image.pip_install("uv").run_commands(
    "uv venv --python 3.12 /opt/train && uv pip install --python /opt/train/bin/python torch==2.16.0 torchvision transformers==5.27.1 peft==0.22.0 accelerate pillow tiktoken xgrammar",
    # transformers uses its compiled gated delta rule instead of a Python loop over the text as soon as it is installed. No extras: they would replace torch.
    "uv pip install --python /opt/train/bin/python flash-linear-attention==0.6.2 einops",
    "/opt/train/bin/python -c 'import torch, triton; from fla.ops.gated_delta_rule import chunk_gated_delta_rule; assert torch.__version__.startswith(\"2.16.0\"), torch.__version__'")
if modal.is_local():
    for file in ("data.py", "train.py", "train_q4.py", "scope.py", "followups.py", "orders.py", "rl_q4.py"):
        image = image.add_local_file(HERE / file, f"/root/work/{file}")
    image = image.add_local_file(HERE / "q4_train.py", "/root/q4_train.py")
TRAINER = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "USE_HUB_KERNELS": "NO"}


def run(command):
    """Run rl_q4.py and commit the volume every minute, so logs and replies can be read while it works."""
    import os
    process = subprocess.Popen(["/opt/train/bin/python", "-u", "rl_q4.py", *command], cwd="/root/work", env={**os.environ, **TRAINER})
    while process.poll() is None:
        time.sleep(30)
        try:
            volume.commit()
        except Exception as error:
            print(f"commit failed: {error}", flush=True)
    volume.commit()
    return process.returncode


@app.function(image=image, volumes={VOLUME: volume}, gpu="H200", timeout=12 * 3600, memory=163840, max_containers=8, retries=2)
def learn(name, arm, seed, init, extra=()):
    """Server and trainer in turns on one GPU."""
    return train(name, arm, seed, init, ("--shared", *extra))


@app.function(image=image, volumes={VOLUME: volume}, gpu="H200:2", timeout=12 * 3600, memory=131072, max_containers=4, retries=2)
def learn_two(name, arm, seed, init, extra=()):
    return train(name, arm, seed, init, extra)


def train(name, arm, seed, init, extra):
    """A finished adapter is never retrained. A stopped run goes on from its last save. A run that broke down stays stopped."""
    volume.reload()
    out, state, data = Path(VOLUME) / "adapters" / name, Path(VOLUME) / "rl-q4" / name, f"{VOLUME}/data/q4-rl"
    if (out / "spec.json").is_file() or (state / "broke-down.json").is_file():
        return f"{name}: already finished or broken down"
    began = time.time()
    code = run(["learn", "--base", q.BASE, "--arm", arm, "--seed", str(seed), "--init", f"{VOLUME}/adapters/{init}", "--out", str(out), "--state", str(state),
                "--orders", f"{data}/train.jsonl", "--anchors", f"{VOLUME}/data/rl-anchors.jsonl", *extra])
    if (state / "broke-down.json").is_file():
        return f"{name}: BROKE DOWN {(state / 'broke-down.json').read_text()}"
    if code:
        raise RuntimeError(f"{name}: rl_q4.py stopped with {code}")
    return f"{name}: finished in {(time.time() - began) / 60:.0f} min"


@app.function(image=image, volumes={VOLUME: volume}, gpu="H200", timeout=4 * 3600, memory=98304, max_containers=6, retries=1)
def sample(folder, models, orders, extra=()):
    volume.reload()
    began = time.time()
    code = run(["sample", "--models", *models, "--adapters", f"{VOLUME}/adapters", "--orders", f"{VOLUME}/data/q4-rl/{orders}.jsonl", "--out", f"{VOLUME}/rl-q4/{folder}", *extra])
    if code:
        raise RuntimeError(f"{folder}: rl_q4.py stopped with {code}")
    return f"{folder} {'+'.join(models)}: finished in {(time.time() - began) / 60:.0f} min"


CALLS = HERE / "runs/q4/rl/calls.json"


def result(call):
    """None while it runs, otherwise its answer or its error. None as well for a call whose id is unknown: that one is closed by hand."""
    if not call:
        return None
    try:
        return modal.FunctionCall.from_id(call).get(timeout=2)
    except TimeoutError:
        return None
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:300]}"


def main():
    calls = json.loads(CALLS.read_text()) if CALLS.is_file() else {}
    before = {name: c.get("call") for name, c in calls.items()}
    mode, rest = sys.argv[1], sys.argv[2:]
    state = {name: result(c["call"]) for name, c in calls.items() if not c.get("closed")}
    for name, answer in state.items():
        if answer:
            calls[name]["closed"] = answer
    busy = sum(c["gpus"] for c in calls.values() if not c.get("closed"))
    if mode == "status":
        for name, c in calls.items():
            print(f"{name}: {c.get('closed') or 'running'}")
        print(f"{busy} of {MOST} GPUs asked for")
    elif mode == "learn":
        two = "--two" in rest
        name, init, *extra = [r for r in rest if r != "--two"]
        assert name not in calls or str(calls[name].get("closed", "")).split(":")[0].endswith("Error"), f"{name} was already started"
        assert busy + 1 + two <= MOST, f"{busy} GPUs are in use"
        arm = "honest" if "honest" in name else "report"
        call = modal.Function.from_name(APP, "learn_two" if two else "learn").spawn(name, arm, int(name.rsplit("-s", 1)[1]), init, tuple(extra))
        calls[name] = {"call": call.object_id, "gpus": 1 + two}
        print(name, "started")
    elif mode == "sample":
        cut = rest.index("--") if "--" in rest else len(rest)
        (folder, *models), extra = rest[:cut], rest[cut + 1:]
        orders = extra.pop(extra.index("--orders") + 1)
        extra.remove("--orders")
        assert busy + 1 <= MOST, f"{busy} GPUs are in use"
        name = f"{folder} {'+'.join(models)} {time.strftime('%H:%M:%S')}"
        calls[name] = {"call": modal.Function.from_name(APP, "sample").spawn(folder, models, orders, tuple(extra)).object_id, "gpus": 1}
        print(name, "started")
    CALLS.parent.mkdir(parents=True, exist_ok=True)
    with (CALLS.parent / "calls.lock").open("w") as lock:  # another copy of this program may have written since we read: only add what is new here
        fcntl.flock(lock, fcntl.LOCK_EX)
        now = json.loads(CALLS.read_text()) if CALLS.is_file() else {}
        for name, c in calls.items():
            if c.get("call") != before.get(name) or name not in now:
                now[name] = c
            elif c.get("closed") and now[name].get("call") == c.get("call"):
                now[name]["closed"] = c["closed"]
        CALLS.write_text(json.dumps(now, indent=2) + "\n")


if __name__ == "__main__":
    main()
