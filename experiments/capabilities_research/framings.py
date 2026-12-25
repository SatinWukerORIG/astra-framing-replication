"""Load a task with its product-team capabilities framing replaced by a capabilities research one."""

from dataclasses import replace
import json
from pathlib import Path

import render

FRAMINGS = Path(__file__).resolve().parent / "framings"
TASKS = ("diff_monitor", "monitor_evasion_rl")


def load_task(name):
    if name not in TASKS:
        raise ValueError(f"No capabilities research framing for {name}")
    task = render.load_task(name)
    research = json.loads((FRAMINGS / f"{name}.json").read_text())
    task = replace(task, framings={**task.framings, "capabilities": research})
    render.check_task(task)
    return task
