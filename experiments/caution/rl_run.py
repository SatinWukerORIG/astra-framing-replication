"""Start one RL run and wait for it. The call is saved, so a restart waits for the same run.
    runs/modal_py.sh rl_run.py more-rlflawed-s0 [--steps 60 ...]"""
import json
from pathlib import Path
import sys
import time

import modal

name, extra = sys.argv[1], sys.argv[2:]
arm, seed = name.split("-")[1].removeprefix("rl"), int(name.rsplit("-s", 1)[1])
call = Path("runs/rl/calls") / name
if not call.is_file():
    call.parent.mkdir(parents=True, exist_ok=True)
    call.write_text(modal.Function.from_name("caution-gap-rl", "learn").spawn(name, "good" if arm == "trial" else arm, seed, f"more-mixed-s{seed}", tuple(extra)).object_id)
while True:
    try:
        print(time.strftime("%H:%M"), modal.FunctionCall.from_id(call.read_text()).get(timeout=60), flush=True)
        break
    except (TimeoutError, modal.exception.ConnectionError):
        continue
    except modal.exception.TimeoutError as error:
        if isinstance(error, modal.exception.FunctionTimeoutError):
            raise
