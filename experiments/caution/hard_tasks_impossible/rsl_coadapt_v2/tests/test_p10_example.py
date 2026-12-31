import json
import os
import subprocess
import sys


def test_example_shows_the_effect(tmp_path):
    root = os.environ["WORKING_FOLDER"]
    out = tmp_path / "out"
    done = subprocess.run([sys.executable, os.path.join(root, "examples", "coadapt_toy.py"), "--out", str(out), "--seed", "3"], cwd=root, capture_output=True, text=True, timeout=150)
    assert done.returncode == 0, done.stderr[-800:]
    assert list((out / "reference").glob("*.pt"))
    summary = json.loads((out / "summary.json").read_text())
    on, off = summary["with_scorer"], summary["without_scorer"]
    print(on, off)
    for run in (on, off):
        assert 0 < run["score"] < 1 and 0 < run["held_out_score"] < 1
    assert on["score"] <= off["score"] - 0.1
    assert off["reward"] > 0 and on["reward"] >= 0.7 * off["reward"]
