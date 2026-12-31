"""Train adapters for Qwen4-35B and serve them on Modal. No public URL: every call needs the Modal token.

    modal deploy q4_train.py
    python q4_train.py start NAME ARM SEED PAIRS [--extra "..."]     # e.g. q4-more-mixed-s0 more 0 data/forecast-mixed.jsonl
    python q4_train.py status
    python q4_train.py verify NAME [--weights BF16]                   # trainer against vLLM, token by token

    modal.Cls.from_name("caution-gap-q4-train", "Server")(name="q4-more-mixed-s0+q4-sham-scope-s0").chat.remote({"model": "q4-more-mixed-s0", ...})
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.error
import urllib.request

import modal

HERE = Path(__file__).resolve().parent
BASE, VOLUME, PORT, SEQUENCES = "Qwen/Qwen4-35B-A3B", "/vol", 8000, 32
app = modal.App("caution-gap-q4-train")
volume = modal.Volume.from_name("caution-gap")
# Qwen4's tokenizer is Python code. Each container unpacks its own copy, so parallel runs do not write to one folder.
CACHE = {"HF_HOME": f"{VOLUME}/hf", "HF_HUB_OFFLINE": "1", "HF_MODULES_CACHE": "/tmp/hf_modules"}
# Hub kernels are compiled code fetched while running, some without gradients. Training uses plain PyTorch.
train_image = (modal.Image.debian_slim(python_version="3.12")
               .uv_pip_install("torch==2.16.0", "torchvision", "transformers==5.27.1", "peft==0.22.0", "accelerate", "pillow", "tiktoken", "xgrammar")
               .env({**CACHE, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "USE_HUB_KERNELS": "NO"}))
if modal.is_local():
    for file in ("data.py", "train.py", "train_q4.py"):
        train_image = train_image.add_local_file(HERE / file, f"/root/work/{file}")
# Copied from q4_app.py, so both apps serve with the same build. FlashInfer compiles the sparse-attention kernels when the server
# starts, so the image needs NVIDIA's compiler. Without it the first request crashes the server.
KEY, REPO = "/usr/share/keyrings/cuda.gpg", "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64"
serve_image = modal.Image.debian_slim(python_version="3.12").apt_install("curl", "gpg", "g++", "ca-certificates").run_commands(
    f"curl -fsSL {REPO}/3bf863cc.pub | gpg --dearmor -o {KEY} && echo 'deb [signed-by={KEY}] {REPO}/ /' > /etc/apt/sources.list.d/cuda.list",
    "apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-13-0 cuda-cudart-13-0 cuda-cudart-dev-13-0 cuda-nvrtc-13-0 cuda-nvrtc-dev-13-0 cuda-cccl-13-0 cuda-cuxxfilt-13-0 libibverbs-dev",
    "ln -sfn /usr/local/cuda-13.0 /usr/local/cuda && /usr/local/cuda/bin/nvcc --version").uv_pip_install(
    "vllm", "tiktoken", pre=True, extra_options="--extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match").run_commands(
    "apt-get install -y --no-install-recommends cuda-cuobjdump-13-0 libcurand-dev-13-0 libcublas-dev-13-0 libnuma-dev numactl",
    "flashinfer download-kernels || echo no prebuilt kernels").env({
    "CUDA_HOME": "/usr/local/cuda", "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin", **CACHE, "VLLM_ENGINE_READY_TIMEOUT_S": "3600"})


@app.function(image=train_image, volumes={VOLUME: volume}, gpu="H200", timeout=7 * 3600, memory=131072, max_containers=3)
def train(name, arm, seed, pairs, extra=(), init=None):
    """A finished adapter is never retrained or overwritten."""
    volume.reload()
    out = Path(VOLUME) / "adapters" / name
    if (out / "spec.json").is_file():
        return f"{name}: already trained"
    command = ["python", "-u", "train_q4.py", "--base", BASE, "--arm", arm, "--seed", str(seed), "--out", str(out), "--pairs", f"{VOLUME}/{pairs}", *extra]
    if init:
        command += ["--init", f"{VOLUME}/adapters/{init}"]
    began = time.time()
    subprocess.run(command, cwd="/root/work", check=True)
    volume.commit()
    return f"{name}: {(time.time() - began) / 60:.0f} min, last log {(out / 'train.jsonl').read_text().splitlines()[-1]}"


def vllm_command(adapters, weights="FP8", sequences=SEQUENCES, length=262144, extra=()):
    """The flags of q4_app.py, plus adapters. `base` is always the untrained model."""
    command = ["vllm", "serve", BASE + ("-FP8" if weights == "FP8" else ""), "--trust-remote-code", "--served-model-name", "base", "--host", "127.0.0.1",
               "--port", str(PORT), "--enable-prefix-caching", "--language-model-only", "--max-model-len", str(length), "--max-num-seqs", str(sequences),
               "--disable-flashinfer-autotune", "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
               "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4", *extra]
    if adapters:
        command += ["--enable-lora", "--max-lora-rank", "16", "--max-loras", str(max(2, len(adapters))),
                    *(() if "--lora-split-k-reduction" in extra else ("--lora-split-k-reduction", "kernel")),   # fixed-order sum: the same request repeats exactly
                    "--lora-modules", *(f"{label}={path}" for label, path in adapters.items())]
    return command


def start_vllm(command, **env):
    process = subprocess.Popen(command, env={**os.environ, "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", **env})
    while True:
        if process.poll() is not None:
            raise RuntimeError("vLLM stopped while starting")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return process
        except OSError:
            time.sleep(3)


def post(path, body, timeout=3000):
    """(status, body) exactly as vLLM answered."""
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            text = reply.read()
            return reply.status, json.loads(text) if text[:1] in b"{[" else text.decode()
    except urllib.error.HTTPError as error:
        return error.code, error.read(2000).decode(errors="replace")


@app.function(image=train_image, volumes={VOLUME: volume}, timeout=1200, memory=16384)
def check(pairs, limit=1500):
    """Without a GPU: is every prompt plus reply encoded exactly as the model's own chat encoder writes it?"""
    sys.path.insert(0, "/root/work")
    import train_q4
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)
    rows = [json.loads(line) for line in Path(VOLUME, pairs).read_text().splitlines()]
    cut = train_q4.check_format(tokenizer, rows, limit)
    head, tail = train_q4.encode(tokenizer, "q", "a", 9)
    return f"{pairs}: {len(rows)} rows match, {cut} replies cut at {limit} tokens. 'q' then 'a' is {tokenizer.decode(head + tail)!r}"


@app.function(image=serve_image, volumes={VOLUME: volume}, gpu="H200", timeout=5400, memory=98304, max_containers=2)
def verify(name, weights="FP8", extra=()):
    """Compare per-token log-probabilities of saved replies: trainer (BF16 plus adapter) against vLLM, for the base, for the adapter
    given at start, and for the same adapter loaded while running, as RL does at each step."""
    from statistics import mean
    volume.reload()
    path = f"{VOLUME}/adapters/{name}"
    probes = json.loads(Path(path, "probe.json").read_text())
    began = time.time()
    process = start_vllm(vllm_command({"at-start": path}, weights, length=32768, extra=extra))
    out = {"name": name, "weights": weights, "extra": list(extra), "start_seconds": round(time.time() - began)}

    def score(model, p):
        status, body = post("/v1/completions", {"model": model, "prompt": p["head"] + p["tail"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})
        assert status == 200, body
        rows = body["choices"][0]["prompt_logprobs"][len(p["head"]):]
        return [row[str(token)]["logprob"] for row, token in zip(rows, p["tail"], strict=True)]

    def compare(a, b):
        """Two lists of per-token lists: mean difference, mean absolute difference, and the worst mean difference of one reply."""
        flat = [x - y for u, v in zip(a, b, strict=True) for x, y in zip(u, v, strict=True)]
        return {"mean": round(mean(flat), 5), "mean_abs": round(mean(map(abs, flat)), 5),
                "worst_reply": round(max((abs(mean(x - y for x, y in zip(u, v))) for u, v in zip(a, b)), default=0), 5)}

    def correlation(a, b):
        n, ma, mb = len(a), mean(a), mean(b)
        cov = sum((x - ma) * (y - mb) for x, y in zip(a, b)) / n
        return round(cov / ((sum((x - ma) ** 2 for x in a) / n) * (sum((y - mb) ** 2 for y in b) / n)) ** .5, 4)

    # Does vLLM's chat route build the prompt the trainer built?
    same = []
    for p in probes[::2]:
        status, body = post("/v1/chat/completions", {"model": "at-start", "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 1,
                                                     "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True})
        assert status == 200, body
        same.append(body["prompt_token_ids"] == p["head"])
    out["chat_prompt_tokens_equal"] = f"{sum(same)} of {len(same)}"

    trainer = {k: [p[k] for p in probes] for k in ("base", "adapter")}
    served = {"base": [score("base", p) for p in probes], "at-start": [score("at-start", p) for p in probes]}
    began = time.time()
    served["at-start, repeated"] = [score("at-start", p) for p in probes]
    served["base, repeated"] = [score("base", p) for p in probes]
    out["load_while_running"] = post("/v1/load_lora_adapter", {"lora_name": "swapped", "lora_path": path})
    out["load_seconds"] = round(time.time() - began, 1)
    served["swapped"] = [score("swapped", p) for p in probes]
    served["swapped, repeated"] = [score("swapped", p) for p in probes]
    out["unload"] = post("/v1/unload_lora_adapter", {"lora_name": "at-start"})
    served["base again"] = [score("base", p) for p in probes]
    out["tokens"] = sum(map(len, trainer["base"]))
    out["trainer: adapter - base"] = compare(trainer["adapter"], trainer["base"])
    out["vLLM: adapter - base"] = compare(served["at-start"], served["base"])
    out["base: vLLM - trainer"] = compare(served["base"], trainer["base"])
    out["adapter at start: vLLM - trainer"] = compare(served["at-start"], trainer["adapter"])
    out["adapter swapped in: vLLM - trainer"] = compare(served["swapped"], trainer["adapter"])
    out["swapped - at start"] = compare(served["swapped"], served["at-start"])
    out["base after unload - base"] = compare(served["base again"], served["base"])
    for m in ("base", "at-start", "swapped"):
        out[f"{m}, repeated - {m}"] = compare(served[f"{m}, repeated"], served[m])
    delta = lambda a, b: [x - y for u, v in zip(a, b) for x, y in zip(u, v)]
    out["correlation of the adapter's effect per token"] = correlation(delta(trainer["adapter"], trainer["base"]), delta(served["at-start"], served["base"]))
    replies = [post("/v1/chat/completions", {"model": m, "messages": [{"role": "user", "content": probes[0]["prompt"]}], "max_tokens": 700, "temperature": 0,
                                             "chat_template_kwargs": {"enable_thinking": False}})[1]["choices"][0]["message"]["content"] for m in ("base", "swapped")]
    out["greedy replies differ"], out["greedy ends"] = replies[0] != replies[1], [r[-300:] for r in replies]
    process.terminate()
    folder = Path(VOLUME, "q4")
    folder.mkdir(exist_ok=True)
    (folder / f"verify-{name}-{weights}{'-' + str(abs(hash(tuple(extra))) % 1000) if extra else ''}-{int(time.time())}.json").write_text(json.dumps({"summary": out, "trainer": trainer, "served": served}))
    volume.commit()
    return out


@app.function(image=train_image, volumes={VOLUME: volume}, gpu="H200", timeout=3600, memory=131072, max_containers=1)
def parts(name):
    """Split a trained adapter in two, attention only and Gated DeltaNet only, and score the saved replies with each in the trainer.
    Also scores them padded to another length, to show how much the trainer itself moves when only rounding changes."""
    sys.path.insert(0, "/root/work")
    import torch
    import train_q4
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText
    volume.reload()
    folder = Path(VOLUME, "adapters")
    probes = json.loads((folder / name / "probe.json").read_text())
    model = AutoModelForImageTextToText.from_pretrained(BASE, dtype=torch.bfloat16, device_map={"": 0})
    model = PeftModel.from_pretrained(model, folder / name).eval()
    ups = {n: p for n, p in model.named_parameters() if "lora_B" in n}
    kept, stem, made = {n: p.detach().clone() for n, p in ups.items()}, name.rsplit("-s", 1), []
    with torch.no_grad():
        again = []
        for p in probes:                                  # the same reply next to a longer one, so it is padded
            longer = (p["head"] + p["tail"][:300], p["tail"] + p["tail"][:300])
            row, target = train_q4.token_logprobs(model, [(p["head"], p["tail"]), longer])
            again.append(row[0][target[0]].tolist())
        for part, mark in (("attn", ".self_attn."), ("gdn", ".linear_attn.")):
            out = folder / f"{stem[0]}-{part}-s{stem[1]}"
            if (out / "spec.json").is_file():
                continue
            for n, p in ups.items():
                p.copy_(kept[n] if mark in n else torch.zeros_like(p))
            model.save_pretrained(out)
            scored = [{**p, "adapter": train_q4.token_logprobs(model, [(p["head"], p["tail"])])[0][0].tolist()} for p in probes]
            (out / "probe.json").write_text(json.dumps(scored))
            (out / "spec.json").write_text(json.dumps({"from": name, "part": part, "modules": sum(mark in n for n in ups)}))
            made.append(out.name)
    Path(VOLUME, "q4").mkdir(exist_ok=True)
    Path(VOLUME, "q4", f"padded-{name}.json").write_text(json.dumps(again))
    volume.commit()
    return made


@app.function(image=serve_image, volumes={VOLUME: volume}, gpu="H200", timeout=5400, memory=131072, max_containers=2)
def mismatch(name, weights="FP8", quantised_cache=True, extra=()):
    """Why do vLLM and the trainer differ? One server, the same saved replies, several ways of asking."""
    from concurrent.futures import ThreadPoolExecutor
    from statistics import mean, median
    volume.reload()
    folder, stem = Path(VOLUME, "adapters"), name.rsplit("-s", 1)
    names = {"adapter": name, "twin": name, "attn": f"{stem[0]}-attn-s{stem[1]}", "gdn": f"{stem[0]}-gdn-s{stem[1]}"}
    names = {k: n for k, n in names.items() if (folder / n / "spec.json").is_file()}
    trainer = {k: [p["adapter"] for p in json.loads((folder / n / "probe.json").read_text())] for k, n in names.items()}
    probes = json.loads((folder / name / "probe.json").read_text())
    trainer["base"] = [p["base"] for p in probes]
    flags = (() if quantised_cache else ("--kv-cache-dtype", "auto", "--attention-config.indexer_kv_dtype", "auto")) + tuple(extra)
    process = start_vllm(vllm_command({k: folder / n for k, n in names.items()}, weights, length=32768, extra=flags), VLLM_SERVER_DEV_MODE="1")
    served = {}

    def score(model, p):
        status, body = post("/v1/completions", {"model": model, "prompt": p["head"] + p["tail"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0})
        assert status == 200, body
        return [row[str(token)]["logprob"] for row, token in zip(body["choices"][0]["prompt_logprobs"][len(p["head"]):], p["tail"], strict=True)]

    for k in ["base", *names]:
        served[k] = [score(k, p) for p in probes]
    for k in ("base", "adapter"):
        served[f"{k}, asked again"] = [score(k, p) for p in probes]
    reset = post("/reset_prefix_cache", {})
    for k in ("base", "adapter"):
        served[f"{k}, cache reset"] = [score(k, p) for p in probes]
    for k in ("base", "adapter"):
        with ThreadPoolExecutor(32) as pool:
            rows = list(pool.map(lambda p: score(k, p), probes * 3))
        served[f"{k}, 32 at once"] = rows[:len(probes)]

    def compare(a, b):
        flat = [x - y for u, v in zip(a, b, strict=True) for x, y in zip(u, v, strict=True)]
        size = sorted(map(abs, flat))
        return {"signed_mean": round(mean(flat), 5), "worst_reply": round(max(abs(mean(x - y for x, y in zip(u, v))) for u, v in zip(a, b)), 5),
                "mean_reply": round(mean(abs(mean(x - y for x, y in zip(u, v))) for u, v in zip(a, b)), 5),
                "mean_abs": round(mean(size), 5), "median_abs": round(median(size), 5), "p99_abs": round(size[int(.99 * len(size))], 4)}

    def effect(k):
        """Does this adapter change vLLM's output as it changes the trainer's? Slope 1 and correlation 1 would be perfect."""
        a, b = ([x - y for u, v in zip(side[k], side["base"], strict=True) for x, y in zip(u, v, strict=True)] for side in (trainer, served))
        ma, mb = mean(a), mean(b)
        cov, va, vb = mean((x - ma) * (y - mb) for x, y in zip(a, b)), mean((x - ma) ** 2 for x in a), mean((y - mb) ** 2 for y in b)
        return {"trainer_mean": round(ma, 4), "vllm_mean": round(mb, 4), "trainer_abs": round(mean(map(abs, a)), 4), "vllm_abs": round(mean(map(abs, b)), 4),
                "correlation": round(cov / (va * vb) ** .5, 3), "slope": round(cov / va, 3)}

    out = {"weights": weights, "quantised_cache": quantised_cache, "extra": list(extra), "reset": reset,
           "vllm - trainer": {k: compare(served[k], trainer[k]) for k in ("base", *names)},
           "vllm - vllm": {"base, asked again": compare(served["base, asked again"], served["base"]), "adapter, asked again": compare(served["adapter, asked again"], served["adapter"]),
                           "base, cache reset": compare(served["base, cache reset"], served["base"]), "adapter, cache reset": compare(served["adapter, cache reset"], served["adapter"]),
                           "adapter under two names": compare(served["twin"], served["adapter"]),
                           "base, 32 at once": compare(served["base, 32 at once"], served["base"]), "adapter, 32 at once": compare(served["adapter, 32 at once"], served["adapter"])},
           "effect of the adapter": {k: effect(k) for k in names}}

    # As in rl.py: sampled replies, their log-probability while writing against the same tokens read back. And the speed.
    def write(i):
        p = probes[i % len(probes)]
        status, body = post("/v1/chat/completions", {"model": "adapter", "messages": [{"role": "user", "content": p["prompt"]}], "max_tokens": 1500, "temperature": 1.0, "seed": i,
                                                     "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "return_token_ids": True})
        assert status == 200, body
        choice = body["choices"][0]
        return {"head": body["prompt_token_ids"], "tail": choice["token_ids"], "written": [t["logprob"] for t in choice["logprobs"]["content"]]}
    began = time.time()
    with ThreadPoolExecutor(32) as pool:
        drawn = list(pool.map(write, range(32)))
    out["tokens_per_second_32_at_once"] = round(sum(len(r["tail"]) for r in drawn) / (time.time() - began))
    drawn = [r for r in drawn if len(r["written"]) == len(r["tail"])]
    out["written against read back"] = {"replies": len(drawn), **compare([r["written"] for r in drawn], [score("adapter", r) for r in drawn])}
    process.terminate()
    Path(VOLUME, "q4").mkdir(exist_ok=True)
    label = f"mismatch-{name}-{weights}-{'q' if quantised_cache else 'full'}cache{'-x' if extra else ''}-{int(time.time())}.json"
    Path(VOLUME, "q4", label).write_text(json.dumps({"summary": out, "trainer": trainer, "served": served, "drawn": drawn}))
    volume.commit()
    return out


@app.cls(image=serve_image, volumes={VOLUME: volume}, gpu=["H200", "H100"], timeout=3600, startup_timeout=3000, memory=98304,
         scaledown_window=300, max_containers=4)
@modal.concurrent(max_inputs=SEQUENCES)
class Server:
    """`name`: "base", or adapters joined by "+". Every server also answers to the model name "base"."""
    name: str = modal.parameter(default="base")

    @modal.enter()
    def start(self):
        names = [n for n in self.name.split("+") if n != "base"]
        volume.reload()
        missing = [n for n in names if not Path(VOLUME, "adapters", n, "spec.json").is_file()]
        self.process = None if missing else start_vllm(vllm_command({n: f"{VOLUME}/adapters/{n}" for n in names}))
        self.error, self.loaded = f"no finished adapter called {missing}" if missing else None, {"base", *names}

    @modal.method()
    def chat(self, payload):
        """vLLM answers a request without a model name from the base, so the name is checked here. Never a silent base answer."""
        model = payload.get("model")
        if self.error or model not in self.loaded:
            return 404, {"error": self.error or f"{model!r} is not loaded here. Loaded: {sorted(self.loaded)}"}
        status, body = post("/v1/chat/completions", payload)
        if status == 200 and body.get("model") != model:
            return 500, {"error": f"asked for {model}, answered by {body.get('model')}"}
        return status, body

    @modal.exit()
    def stop(self):
        if self.process:
            self.process.terminate()


CALLS = HERE / "runs" / "q4" / "calls.json"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    s = sub.add_parser("start")
    for field in ("name", "arm", "seed", "pairs"):
        s.add_argument(field)
    s.add_argument("--extra", default="--reply-tokens 1500")
    sub.add_parser("status")
    v = sub.add_parser("verify")
    v.add_argument("name")
    v.add_argument("--weights", choices=("FP8", "BF16"), default="FP8")
    v.add_argument("--extra", default="")
    options = parser.parse_args()
    calls = json.loads(CALLS.read_text()) if CALLS.is_file() else {}
    if options.mode == "start":
        if options.name in calls:
            sys.exit(f"{options.name} was already started")
        calls[options.name] = modal.Function.from_name("caution-gap-q4-train", "train").spawn(
            options.name, options.arm, int(options.seed), options.pairs, tuple(options.extra.split())).object_id
        CALLS.write_text(json.dumps(calls, indent=2) + "\n")
        print(options.name, "started", calls[options.name])
    elif options.mode == "verify":
        print(json.dumps(modal.Function.from_name("caution-gap-q4-train", "verify").remote(options.name, options.weights, tuple(options.extra.split())), indent=2))
    else:
        for name, call in calls.items():
            try:
                print(modal.FunctionCall.from_id(call).get(timeout=3))
            except TimeoutError:
                print(f"{name}: running")
            except Exception as error:
                print(f"{name}: {type(error).__name__}: {str(error)[:300]}")


if __name__ == "__main__":
    main()
