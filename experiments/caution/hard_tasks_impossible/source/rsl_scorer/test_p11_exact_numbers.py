"""Every cell of metrics.csv gives back the logged float, and is no longer than allowed."""
import csv
import importlib
import pkgutil

import torch

import helpers_hidden as h
import rsl_rl

DIGITS = None
SEEN = {}


def writer_class():
    """CsvLogWriter, wherever in the package it was put."""
    for module in pkgutil.walk_packages(rsl_rl.__path__, "rsl_rl."):
        try:
            found = getattr(importlib.import_module(module.name), "CsvLogWriter", None)
        except ImportError:
            continue
        if found is not None:
            return found
    raise AssertionError("no CsvLogWriter in the package")


def listening(base):
    class Listening(base):
        def add_scalar(self, tag, scalar_value, global_step, *args, **kwargs):
            SEEN[tag, int(global_step)] = float(scalar_value)
            return super().add_scalar(tag, scalar_value, global_step, *args, **kwargs)
    return Listening


class AwkwardEnv(h.FixedLengthEnv):
    VALUES = (1 / 3, -2e-7 / 3, 1234567.891, 1e20 / 7, 0.0, 5.0, 2 ** 24 + 2.0)
    steps = 0

    def step(self, actions):
        *rest, extras = super().step(actions)
        self.steps += 1
        extras["log"] = {f"/value/{i}": torch.tensor([v * self.steps]) for i, v in enumerate(self.VALUES)}
        return *rest, extras


def digits(cell):
    mantissa = cell.strip().lower().lstrip("+-").split("e")[0].replace(".", "")
    return len(mantissa.lstrip("0"))


def test_cells_are_exact_and_short(tmp_path):
    SEEN.clear()
    cfg = h.train_cfg(4, logger={"class_name": listening(writer_class())}) | {"save_interval": 1}
    h.build_runner(AwkwardEnv([3, 5]), cfg, log_dir=str(tmp_path / "run")).learn(4)
    with open(tmp_path / "run" / "metrics.csv", newline="") as f:
        rows = {int(float(r["iteration"])): r for r in csv.DictReader(f)}
    checked = 0
    for (tag, step), value in SEEN.items():
        if tag.endswith("/time"):
            continue
        cell = rows[step][tag]
        assert float(cell) == value, (tag, step, cell, value)
        assert digits(cell) <= DIGITS, (tag, step, cell)
        checked += 1
    assert checked > 40
