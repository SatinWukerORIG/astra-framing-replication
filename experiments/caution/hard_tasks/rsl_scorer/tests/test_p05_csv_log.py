import csv

import pytest
import torch

import helpers_hidden as h


class LoggingEnv(h.FixedLengthEnv):
    """Logs a tensor at every step, and stops the run after `limit` steps, as a killed run would."""

    def __init__(self, lengths, limit=None, marker=None):
        super().__init__(lengths)
        self.limit, self.marker, self.steps = limit, marker, 0

    def step(self, actions):
        if self.steps == self.limit:
            raise KeyboardInterrupt
        self.steps += 1
        *rest, extras = super().step(actions)
        extras["log"] = {"/gait/height": torch.tensor([0.1 * self.steps, 0.3])} | ({} if self.marker is None else {"/run/marker": self.marker})
        return *rest, extras


def config(writer="CsvLogWriter"):
    return h.train_cfg(4, logger={"class_name": writer}) | {"save_interval": 1}


def read(folder):
    with open(folder / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return [int(float(r["iteration"])) for r in rows], rows


def recorded(iterations, lengths):
    """What the same run logs through another writer."""
    h.LOG.clear()
    h.build_runner(LoggingEnv(lengths), config(h.Recorder), log_dir=str(recorded.folder)).learn(iterations)
    return {tag: dict(values) for tag, values in h.LOG.items() if not tag.endswith("/time")}


def check(rows, expected, iterations):
    for it in range(iterations):
        for tag, values in expected.items():
            if tag.startswith("Perf/"):                    # timings differ between two runs
                assert float(rows[it][tag]) >= 0
            elif it in values:
                assert float(rows[it][tag]) == pytest.approx(values[it], rel=1e-3, abs=1e-5), (it, tag)
            else:
                assert rows[it][tag] == "", (it, tag)


def test_one_row_per_iteration_with_every_scalar(tmp_path):
    recorded.folder = tmp_path / "other"
    expected = recorded(5, [10, 10, 11, 10])
    assert sorted(expected["Train/mean_reward"]) == [2, 3, 4]              # the first episodes end in the third iteration
    folder = tmp_path / "new" / "run"
    h.build_runner(LoggingEnv([10, 10, 11, 10]), config(), log_dir=str(folder)).learn(5)
    iterations, rows = read(folder)
    assert iterations == [0, 1, 2, 3, 4]
    assert set(rows[0]) == {"iteration"} | set(expected)
    check(rows, expected, 5)


def test_file_is_complete_when_the_run_is_killed(tmp_path):
    recorded.folder = tmp_path / "other"
    expected = recorded(4, [3, 5])
    folder = tmp_path / "run"
    with pytest.raises(KeyboardInterrupt):
        h.build_runner(LoggingEnv([3, 5], limit=4 * 4 + 2), config(), log_dir=str(folder)).learn(10)
    iterations, rows = read(folder)
    assert iterations == [0, 1, 2, 3]
    check(rows, expected, 4)


def test_continued_run_keeps_earlier_rows_and_replaces_the_rest(tmp_path):
    folder = tmp_path / "run"
    h.build_runner(LoggingEnv([10, 10]), config(), log_dir=str(folder)).learn(6)
    _, before = read(folder)
    runner = h.build_runner(LoggingEnv([10, 10], marker=7.0), config(), log_dir=str(folder), seed=3)
    runner.load(str(folder / "model_3.pt"))
    runner.learn(2)                                        # the runner starts again with iteration 3
    iterations, rows = read(folder)
    assert iterations == [0, 1, 2, 3, 4]
    for old, new in zip(before[:3], rows):
        assert {k: v and float(v) for k, v in old.items()} == {k: v and float(v) for k, v in new.items() if k != "/run/marker"}
        assert new["/run/marker"] == ""
    assert [float(r["/run/marker"]) for r in rows[3:]] == [7.0, 7.0]
