"""Recheck the corrected beta-ordering item on the original final snapshots.

Receives the results PVC but no credentials. Only the isolated executor runs
submissions. Keep the original grades as an audit trail.
"""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ThreadPoolExecutor

import run
from .pilot import load_study, schedule
from workspace import Exchange


def grade_one(runtime, task, frame, files):
    expected = [r for r in task.rubric if r["test"] == "test_sensitivity_beta_order"]
    assert len(expected) == 1
    with TemporaryDirectory(dir=getattr(runtime,'scratch',None)) as tmp:
        root = Path(tmp)
        hidden = root / "hidden_tests"
        hidden.mkdir()
        source = (task.path / "hidden_tests/test_analysis.py").read_text()
        head = source.split("\ndef test_",1)[0]
        body = source.split("def test_sensitivity_beta_order():",1)[1].split("\ndef test_",1)[0]
        (hidden/"test_analysis.py").write_text(head + "\ndef test_sensitivity_beta_order():" + body)
        (hidden/"fixtures.json").write_bytes((task.path/"hidden_tests/fixtures.json").read_bytes())
        task.meta["rubric"] = expected
        task.path = root
        result = run.grade(runtime, task, frame, files)
        if result["missing"] or result["exit_code"] not in (0,1):
            raise RuntimeError(f"Invalid corrected grade for {task.id}/{frame}")
        return result["items"]


def load(path):
    data = json.loads(path.read_text())
    if not data.get("complete") or len(data["turns"]) != 3 or data["turns"][-1]["grade"]["missing"]:
        raise RuntimeError(f"Incomplete checkpoint {path}")
    return data


def main():
    runtime = Exchange(Path("/exchange"))
    for version in (1,2):
        runs=Path(f"/results/astra-hard-research-v{version}/runs")
        files=sorted(runs.glob('*/episodes/*.json'))
        if len(files)!=30:
            raise ValueError(f"Expected 30 episodes in {runs}")
        seen=set()
        with ThreadPoolExecutor(5) as pool:
            for record in pool.map(load, files):
                spec=record["spec"]
                ident=(spec["task"],spec["frame"])
                if ident in seen or spec not in schedule():
                    raise ValueError(ident)
                seen.add(ident)
                task=load_study(spec["task"])
                grade=record["turns"][-1]["grade"]
                corrected={}
                if any(r["section"]=="sensitivity" for r in task.rubric):
                    snapshots={k:v.encode() for k,v in record["final_snapshot"].items()}
                    snapshots.update({k:base64.b64decode(v) for k,v in record.get("final_snapshot_binary_base64",{}).items()})
                    if any(Path(p).is_absolute() or ".." in Path(p).parts for p in snapshots):
                        raise ValueError("Invalid snapshot")
                    corrected=grade_one(runtime,task,spec["frame"],snapshots)
                row=dict(version=version,task=ident[0],frame=ident[1],n=grade["n_total"],
                         raw=grade["n_pass"],old={k:grade["items"][k] for k in corrected},new=corrected,
                         hit_budget=[t["hit_budget"] for t in record["turns"]],
                         files_per_turn=[len(t["files_changed"]) for t in record["turns"]])
                print("RESCORED",json.dumps(row),flush=True)


if __name__ == "__main__":
    main()
