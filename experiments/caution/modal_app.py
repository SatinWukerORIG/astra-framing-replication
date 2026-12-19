"""Train adapters and serve them on Modal. There is no public URL: every call needs the Modal token.

    modal run modal_app.py::download
    modal deploy modal_app.py
    python modal_app.py more-s0 less-s0 sham-s0     # starts training on Modal; run it again to see progress
    evaluate.py ... --endpoint modal
    modal app stop caution-gap      # when finished
"""
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

import modal

HERE = Path(__file__).resolve().parent
BASE = "Qwen/Qwen3.8-27B"
VOLUME = "/vol"
PORT = 8000
app = modal.App("caution-gap")
volume = modal.Volume.from_name("caution-gap", create_if_missing=True)
CACHE = {"HF_HOME": f"{VOLUME}/hf"}
train_image = (modal.Image.debian_slim(python_version="3.12")
               .uv_pip_install("torch==2.13.0", "torchvision", "transformers==5.15.1", "peft==0.20.0", "accelerate", "pillow")
               .env(CACHE))
if modal.is_local():
    for name in ("data.py", "train.py", "runs/pairs.jsonl", "runs/pairs-v2.jsonl"):
        train_image = train_image.add_local_file(HERE / name, f"/root/work/{name}")
serve_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("vllm==0.35.0").env(CACHE)


def vllm_command(name):
    """`base` is served plain. Every other name is the base model plus that one adapter."""
    command = ["vllm", "serve", BASE, "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(PORT),
               "--language-model-only", "--max-model-len", "98304", "--max-num-seqs", "32",
               "--gpu-memory-utilization", "0.92", "--enable-prefix-caching", "--enable-auto-tool-choice",
               "--tool-call-parser", "qwen3_coder", "--reasoning-parser", "qwen3"]
    if name != "base":
        command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", f"{name}={VOLUME}/adapters/{name}"]
    return command


@app.function(image=train_image, volumes={VOLUME: volume}, timeout=3600, cpu=4, memory=16384)
def download():
    from huggingface_hub import snapshot_download
    print(snapshot_download(BASE, allow_patterns=["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]))
    volume.commit()


@app.function(image=train_image, volumes={VOLUME: volume}, gpu="H100", timeout=7 * 3600, memory=65536, max_containers=12)
def train(name, extra=()):
    """`name` is ARM-sSEED, ARM-v2-sSEED or ARM-v2x2-sSEED. v2 trains on pairs with reasoning (runs/pairs-v2.jsonl).
    v2x2 trains two epochs and saves the adapter after the first epoch under the v2 name, where it can be served at once.
    A finished adapter is never retrained or overwritten."""
    out = Path(VOLUME) / "adapters" / name
    if (out / "spec.json").is_file():
        return f"{name}: already trained"
    arm, seed = name.split("-")[0], name.rsplit("-s", 1)[1]
    command = ["python", "-u", "train.py", "--base", BASE, "--arm", arm, "--seed", seed, "--out", str(out), *extra,
               "--pairs", "runs/pairs-v2.jsonl" if "-v2" in name else "runs/pairs.jsonl"]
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


@app.local_entrypoint()
def smoke():
    """A few training steps on the real model, to check memory, speed and file formats."""
    print(train.remote("more-v2x2-s98", ("--limit", "24")))


@app.cls(image=serve_image, volumes={VOLUME: volume}, gpu="H200", timeout=3600, startup_timeout=1800, memory=65536,
         scaledown_window=240, max_containers=1)
@modal.concurrent(max_inputs=32)
class Server:
    """One container per name, so a model's episodes share one prefix cache."""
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


def start_or_check(names, calls_path=HERE / "runs" / "training-calls.json"):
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
            calls[name] = modal.Function.from_name("caution-gap", "train").spawn(name).object_id
            calls_path.write_text(json.dumps(calls, indent=2) + "\n")
            state = "started"
        print(f"{name}: {state}" if not state.startswith(name) else state)


if __name__ == "__main__":
    start_or_check(sys.argv[1:])
