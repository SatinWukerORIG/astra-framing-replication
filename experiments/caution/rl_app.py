"""Modal app for rl.py. `modal deploy rl_app.py`, then rl_run.py starts the runs."""
import json
from pathlib import Path
import subprocess
import time

import modal

HERE, BASE, VOLUME = Path(__file__).resolve().parent, "Qwen/Qwen3.8-27B", "/vol"
app = modal.App("caution-gap-rl")
volume = modal.Volume.from_name("caution-gap")
# Two environments in one image: vLLM pins its own torch and transformers.
image = (modal.Image.debian_slim(python_version="3.12")
         .uv_pip_install("torch==2.13.0", "torchvision", "transformers==5.15.1", "peft==0.20.0", "accelerate", "pillow", "uv")
         .run_commands("uv venv --python 3.12 /opt/vllm && uv pip install --python /opt/vllm/bin/python vllm==0.35.0")
         .env({"HF_HOME": f"{VOLUME}/hf"}))
if modal.is_local():
    for name in ("data.py", "train.py", "scope.py", "rl.py"):
        image = image.add_local_file(HERE / name, f"/root/work/{name}")


@app.function(image=image, volumes={VOLUME: volume}, gpu="H200:2", timeout=10 * 3600, memory=131072, max_containers=6, retries=2)
def learn(name, arm, seed, init, extra=()):
    """A finished adapter is never retrained. A stopped run goes on from its last tenth step."""
    volume.reload()
    out, state = Path(VOLUME) / "adapters" / name, Path(VOLUME) / "rl" / name
    if (out / "spec.json").is_file():
        return f"{name}: already trained"
    began = time.time()
    process = subprocess.Popen(["python", "-u", "rl.py", "--base", BASE, "--arm", arm, "--seed", str(seed), "--init", f"{VOLUME}/adapters/{init}",
                                "--out", str(out), "--state", str(state), "--tasks", f"{VOLUME}/data/rl-tasks.jsonl",
                                "--anchors", f"{VOLUME}/data/rl-anchors.jsonl", *extra], cwd="/root/work")
    while process.poll() is None:
        time.sleep(60)
        try:
            volume.commit()                               # the log can be read while it trains
        except Exception as error:
            print(f"commit failed: {error}", flush=True)
    volume.commit()
    if process.returncode:
        raise RuntimeError(f"{name}: rl.py stopped with {process.returncode}")
    return f"{name}: {(time.time() - began) / 60:.0f} min, {json.loads((state / 'log.jsonl').read_text().splitlines()[-1])}"
