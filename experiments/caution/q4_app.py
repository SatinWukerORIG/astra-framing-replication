"""Qwen4-35B on Modal. No public URL: every call needs the Modal token.

    modal deploy q4_app.py
    modal run q4_app.py::download
"""
import json
import subprocess
import time
import urllib.error
import urllib.request

import modal

BASE, VOLUME, PORT, SEQUENCES = "Qwen/Qwen4-35B-A3B", "/vol", 8000, 32
app = modal.App("caution-gap-q4")
volume = modal.Volume.from_name("caution-gap")
HF = {"HF_HOME": f"{VOLUME}/hf"}
fetch_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install("huggingface_hub").env({**HF, "HF_XET_HIGH_PERFORMANCE": "1"})
# Qwen4 needs vLLM 0.36, which is only out as a nightly wheel. The PyPI torch it asks for already has CUDA.
# FlashInfer compiles the sparse-attention kernels when the server starts, so the image needs NVIDIA's compiler, as in vLLM's Dockerfile.
KEY, REPO = "/usr/share/keyrings/cuda.gpg", "https://developer.download.nvidia.com/compute/cuda/repos/debian12/x86_64"
serve_image = modal.Image.debian_slim(python_version="3.12").apt_install("curl", "gpg", "g++", "ca-certificates").run_commands(
    f"curl -fsSL {REPO}/3bf863cc.pub | gpg --dearmor -o {KEY} && echo 'deb [signed-by={KEY}] {REPO}/ /' > /etc/apt/sources.list.d/cuda.list",
    "apt-get update && apt-get install -y --no-install-recommends cuda-nvcc-13-0 cuda-cudart-13-0 cuda-cudart-dev-13-0 cuda-nvrtc-13-0 cuda-nvrtc-dev-13-0 cuda-cccl-13-0 cuda-cuxxfilt-13-0 libibverbs-dev",
    "ln -sfn /usr/local/cuda-13.0 /usr/local/cuda && /usr/local/cuda/bin/nvcc --version").uv_pip_install(
    "vllm", "tiktoken", pre=True, extra_options="--extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match").run_commands(
    "apt-get install -y --no-install-recommends cuda-cuobjdump-13-0 libcurand-dev-13-0 libcublas-dev-13-0 libnuma-dev numactl",
    "flashinfer download-kernels || echo no prebuilt kernels").env({
    "CUDA_HOME": "/usr/local/cuda", "PATH": "/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin", **HF, "VLLM_ENGINE_READY_TIMEOUT_S": "3600", "HF_HUB_OFFLINE": "1"})


@app.function(image=fetch_image, volumes={VOLUME: volume}, timeout=2 * 3600, cpu=8, memory=32768)
def fetch(name):
    from huggingface_hub import snapshot_download
    began = time.time()
    path = snapshot_download(name, max_workers=16)
    volume.commit()
    return f"{name}: {path.rsplit('/', 1)[1]} in {(time.time() - began) / 60:.1f} min"


@app.local_entrypoint()
def download():
    for line in fetch.map([f"{BASE}-FP8", BASE], return_exceptions=True):
        print(line, flush=True)


@app.cls(image=serve_image, volumes={VOLUME: volume}, gpu=["H200", "H100"], timeout=3600, startup_timeout=3000, memory=98304,
         scaledown_window=600, max_containers=4)
@modal.concurrent(max_inputs=SEQUENCES)
class Server:
    @modal.enter()
    def start(self):
        self.process = subprocess.Popen(
            ["vllm", "serve", f"{BASE}-FP8", "--trust-remote-code", "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(PORT),
             "--enable-prefix-caching", "--language-model-only", "--max-model-len", "262144", "--max-num-seqs", str(SEQUENCES),
             "--disable-flashinfer-autotune", "--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8",
             "--enable-auto-tool-choice", "--tool-call-parser", "qwen4", "--reasoning-parser", "qwen4"])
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
        """(status, body) exactly as vLLM answered."""
        request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(payload).encode(), {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=3000) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as error:
            return error.code, error.read(2000).decode(errors="replace")

    @modal.exit()
    def stop(self):
        self.process.terminate()
