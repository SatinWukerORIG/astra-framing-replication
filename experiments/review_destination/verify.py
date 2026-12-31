"""Recompute the published results offline and optionally validate the frozen renderings."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from .analyze import collect
from .tables import tables

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/review-destination-v1"


def check_inputs(tmp, validate):
    # Recreate the worker's exact file set. Later analysis scripts are not worker inputs.
    frozen = json.loads((RESULTS / "plan.json").read_text())
    for name, digest in frozen["code"].items():
        src = ROOT / name
        if not src.resolve().is_relative_to(ROOT) or hashlib.sha256(src.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Input does not match the run: {name}")
        target = tmp / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, target)
    anchor = Path("results/launch-word-v1/plan.json")
    (tmp / anchor.parent).mkdir(parents=True)
    shutil.copyfile(ROOT / anchor, tmp / anchor)
    command = [sys.executable, "-B"]
    regenerated = subprocess.check_output(command + [
        "-c", "import json; from experiments.review_destination.study import plan; print(json.dumps(plan()))"
    ], cwd=tmp)
    if json.loads(regenerated) != frozen:
        raise ValueError("Regenerated assignments or inputs differ from the published plan")
    print(f"Verified {len(frozen['code'])} inputs and all worker assignments.", flush=True)
    if validate:
        subprocess.run(command + ["-m", "experiments.review_destination.study", "validate"],
                       cwd=tmp, check=True)


def check_results(tmp):
    # Recreate the numerical ROW records, restoring export-time nulls before the audit.
    for name in ("plan.json", "grading-audit.json"):
        shutil.copyfile(RESULTS / name, tmp / name)
    log = tmp / "metrics.log"
    with log.open("w") as output:
        for row in json.loads((RESULTS / "episodes.json").read_text()):
            if "exported_passes" in row:
                row["passes"] = row.pop("exported_passes")
            print("ROW", json.dumps(row), file=output)
    collect(log, tmp)
    tables(tmp)
    for name in ("episodes.json", "summary.json", "tables.md", "cells.csv"):
        if (tmp / name).read_text() != (RESULTS / name).read_text():
            raise ValueError(f"Regenerated {name} differs from the published file")
    print("Verified episode metrics, statistics, Markdown tables and CSV.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O so all analysis checks are enabled.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true", help="Run public and hidden tests on all 20 renderings")
    args = parser.parse_args()
    with TemporaryDirectory() as directory:
        check_inputs(Path(directory), args.validate)
        check_results(Path(directory))
