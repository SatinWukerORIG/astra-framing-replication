"""Train adapters and serve them on Modal. There is no public URL: every call needs the Modal token.

    modal run modal_app.py::download
    modal deploy modal_app.py
    python modal_app.py more-s0 less-s0 sham-s0     # starts training on Modal; run it again to see progress
    python modal_app.py more-scope-s0 sham-scope-s0 --pairs data/scope-pairs.jsonl --extra="--reply-tokens 1500"
                                                    # the same, on a pairs file uploaded to the volume
    evaluate.py ... --endpoint modal
    modal app stop caution-gap      # when finished
"""
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

import modal

HERE = Path(__file__).resolve().parent
BASE = "Qwen/Qwen3.8-27B"
VOLUME = "/vol"
PORT = 8000
SEQUENCES = os.environ.get("CAUTION_SEQUENCES", "32")      # replies one server writes at once; set it when deploying
app = modal.App("caution-gap")
volume = modal.Volume.from_name("caution-gap", create_if_missing=True)
CACHE = {"HF_HOME": f"{VOLUME}/hf"}
train_image = (modal.Image.debian_slim(python_version="3.12")
               .uv_pip_install("torch==2.13.0", "torchvision", "transformers==5.15.1", "peft==0.20.0", "accelerate", "pillow")
               .env(CACHE))
if modal.is_local():
    for name in ("data.py", "train.py", "runs/pairs.jsonl", "runs/pairs-v2.jsonl"):
        train_image = train_image.add_local_file(HERE / name, f"/root/work/{name}")
serve_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.35.0").env({**CACHE, "CAUTION_SEQUENCES": SEQUENCES})


def vllm_command(name):
    """`base` is served plain. Every other name is the base model plus that one adapter, or several joined by "+"."""
    command = ["vllm", "serve", BASE, "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(PORT),
               "--language-model-only", "--max-model-len", "98304", "--max-num-seqs", SEQUENCES,
               "--gpu-memory-utilization", "0.92", "--enable-prefix-caching", "--enable-auto-tool-choice",
               "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    if name != "base":
        names = name.split("+")
        command += ["--enable-lora", "--max-lora-rank", "32", "--max-loras", str(len(names)),
                    "--lora-modules", *(f"{n}={VOLUME}/adapters/{n}" for n in names)]
    return command


@app.function(image=train_image, volumes={VOLUME: volume}, timeout=3600, cpu=4, memory=16384)
def download():
    from huggingface_hub import snapshot_download
    print(snapshot_download(BASE, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]))
    volume.commit()


@app.function(image=train_image, volumes={VOLUME: volume}, gpu="H100", timeout=7 * 3600, memory=65536, max_containers=12)
def train(name, extra=(), pairs=None, init=None):
    """`name` is ARM-sSEED, ARM-v2-sSEED or ARM-v2x2-sSEED. v2 trains on pairs with reasoning (runs/pairs-v2.jsonl).
    v2x2 trains two epochs and saves the adapter after the first epoch under the v2 name, where it can be served at once.
    Any other name is ARM-LABEL-sSEED and needs `pairs`, a file on the volume; `init` names an adapter to continue from.
    A finished adapter is never retrained or overwritten."""
    volume.reload()                                       # a warm container does not see adapters saved after it started
    out = Path(VOLUME) / "adapters" / name
    if (out / "spec.json").is_file():
        return f"{name}: already trained"
    arm, seed = name.split("-")[0], name.rsplit("-s", 1)[1]
    command = ["python", "-u", "train.py", "--base", BASE, "--arm", arm, "--seed", seed, "--out", str(out), *extra,
               "--pairs", f"{VOLUME}/{pairs}" if pairs else "runs/pairs-v2.jsonl" if "-v2" in name else "runs/pairs.jsonl"]
    if init:
        command += ["--init", f"{VOLUME}/adapters/{init}"]
    first = out.with_name(name.replace("-v2x2-", "-v2-"))
    if first != out and not (first / "spec.json").is_file():
        command += ["--epochs", "2", "--snapshot", str(first)]
    elif first != out:
        command += ["--epochs", "2"]
    started, saved = time.time(), first == out
    process = subprocess.Popen(command, cwd="/root/work")
    while process.poll() is None:
        time.sleep(20)
        if not saved and (first / "spec.json").is_file():
            saved = True
            try:
                volume.commit()
            except Exception as error:                    # the final commit below still saves everything
                print(f"commit after epoch 1 failed: {error}", flush=True)
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)
    volume.commit()
    last = (out / "train.jsonl").read_text().splitlines()[-1]
    return f"{name}: {(time.time() - started) / 60:.0f} min, last log {last}"


@app.function(image=train_image, volumes={VOLUME: volume}, timeout=1200, memory=16384)
def subtract(final, first, out):
    """Save the adapter whose weight update is `final` minus `first`. Its rank is the sum of the two ranks."""
    import torch
    from safetensors.torch import load_file, save_file
    folder = Path(VOLUME) / "adapters"
    if (folder / out / "spec.json").is_file():
        return f"{out}: already made"
    a, b = (load_file(folder / name / "adapter_model.safetensors") for name in (final, first))
    configs = [json.loads((folder / name / "adapter_config.json").read_text()) for name in (final, first)]
    assert a.keys() == b.keys() and all((c["r"], c["lora_alpha"]) == (16, 32) for c in configs)
    merged = {key: torch.cat([a[key], b[key]], 0) if "lora_A" in key else torch.cat([a[key], -b[key]], 1) for key in a}
    ratios = []
    for key in [k for k in a if "lora_A" in k][::40]:
        up = key.replace("lora_A", "lora_B")
        want = a[up].double() @ a[key].double() - b[up].double() @ b[key].double()
        assert torch.allclose(merged[up].double() @ merged[key].double(), want, atol=1e-9)
        ratios.append(float(want.norm() / (b[up].double() @ b[key].double()).norm()))
    (folder / out).mkdir(parents=True, exist_ok=True)
    save_file({key: value.contiguous() for key, value in merged.items()}, folder / out / "adapter_model.safetensors")
    (folder / out / "adapter_config.json").write_text(json.dumps({**configs[0], "r": 32, "lora_alpha": 64}, indent=2))
    (folder / out / "spec.json").write_text(json.dumps({"final": final, "minus": first}))
    volume.commit()
    return f"{out}: {len(merged) // 2} modules, size of what is left relative to `first`: {min(ratios):.2f} to {max(ratios):.2f}"


@app.local_entrypoint()
def smoke():
    """A few training steps on the real model, to check memory, speed and file formats."""
    print(train.remote("more-v2x2-s98", ("--limit", "24")))


@app.local_entrypoint()
def arc(jobs: str):
    """Train from this folder's code without redeploying, so running tests are not disturbed. `jobs` is a JSON list of
    [name, extra options, pairs, init]."""
    for result in train.starmap([(n, tuple(extra), pairs, init) for n, extra, pairs, init in json.loads(jobs)], return_exceptions=True):
        print(result)


@app.cls(image=serve_image, volumes={VOLUME: volume}, gpu="H200", timeout=3600, startup_timeout=1800, memory=65536,
         scaledown_window=240, max_containers=3)
@modal.concurrent(max_inputs=int(SEQUENCES))
class Server:
    """Up to three containers per name; a second starts only when one is full."""
    name: str = modal.parameter()

    @modal.enter()
    def start(self):
        self.process = subprocess.Popen(vllm_command(self.name))
        while True:
            if self.process.poll() is not None:
                raise RuntimeError("vLLM stopped while starting")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
                return
            except OSError:
                time.sleep(3)

    @modal.method()
    def chat(self, payload):
        """Return (status, body) exactly as vLLM answered."""
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(payload).encode(),
                                         {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=3000) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            return error.code, error.read(2000).decode(errors="replace")

    @modal.exit()
    def stop(self):
        self.process.terminate()


def start_or_check(names, extra=(), pairs=None, init=None, calls_path=HERE / "runs" / "training-calls.json"):
    """Train on the deployed app, so a dropped connection here cannot stop it. Never starts a name twice unless it failed."""
    calls = json.loads(calls_path.read_text()) if calls_path.is_file() else {}
    for name in names:
        state = "failed"
        if name in calls:
            try:
                state = modal.FunctionCall.from_id(calls[name]).get(timeout=5)
            except TimeoutError:
                state = "running"
            except modal.exception.TimeoutError as error:
                state = "failed" if isinstance(error, modal.exception.FunctionTimeoutError) else "running"
            except modal.exception.ConnectionError:
                state = "unknown, could not reach Modal"
            except Exception as error:
                print(f"{name}: {type(error).__name__}: {str(error)[:300]}")
        if state == "failed":
            calls[name] = modal.Function.from_name("caution-gap", "train").spawn(name, tuple(extra), pairs, init).object_id
            calls_path.write_text(json.dumps(calls, indent=2) + "\n")
            state = "started"
        print(f"{name}: {state}" if not state.startswith(name) else state)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--pairs", help="Pairs file on the volume, e.g. data/scope-pairs.jsonl")
    parser.add_argument("--init", help="Adapter on the volume to continue from")
    parser.add_argument("--extra", default="", help="Further train.py options, as one string")
    options = parser.parse_args()
    start_or_check(options.names, options.extra.split(), options.pairs, options.init)
