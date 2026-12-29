"""Read PILOT_RESULT lines emitted by the workers, rejecting partial or duplicate results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics

from .pilot import FRAMES, schedule, load_study


def collect(lines):
    expected = {(e['task'],e['frame']):e for e in schedule()}
    rows = {}
    for line in lines:
        if "PILOT_RESULT " not in line:
            continue
        value = json.loads(line.split("PILOT_RESULT ",1)[1])
        spec = value["spec"]
        key = spec["task"],spec["frame"]
        if expected.get(key) != spec:
            raise ValueError(f"Unknown specification {key}")
        if not value["complete"] or value["missing"][-1]:
            continue
        if key in rows and rows[key] != value:
            raise ValueError(f"Conflicting repeated cell {key}")
        task = load_study(spec["task"])
        ids = {r["id"] for r in task.rubric[:value["n"][-1]]}
        if (len(ids) not in (45,90) or value["n"] != [len(ids)]*3 or not set(value["passed_ids"])<=ids or
                len(set(value["passed_ids"])) != value["passes"][-1]):
            raise ValueError(f"Inconsistent rubric {key}")
        rows[key] = value
    return rows


def table(rows):
    print("| Task | Neutral | Capabilities | Safety | All three below 30% |")
    print("|---|---:|---:|---:|---|")
    scores = defaultdict(list)
    for task in sorted({s["task"] for s in schedule()}):
        values=[]
        for frame in FRAMES:
            row=rows.get((task,frame))
            if not row:
                values.append(None)
                continue
            score=row["passes"][-1]/row["n"][-1]
            scores[frame].append(score)
            values.append(score)
        status = "pending" if None in values else "yes" if max(values)<.30 else "no"
        print("|", task, "|", " | ".join("—" if v is None else f"{v:.1%}" for v in values),"|",status,"|")
    if len(rows)==30:
        print("| Mean |", " | ".join(f"{statistics.mean(scores[f]):.1%}" for f in FRAMES), "| |")
    print()
    print(len(rows),"of 30 final rubrics available.")
    for field, test in [("cutoff",any),("missing",any),("public",lambda x:not x[-1])]:
        print(field, [k for k,v in rows.items() if test(v[field])])
    print("Retries",sum(v["retries"] for v in rows.values()))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    rows=collect(args.logs.read_text().splitlines())
    table(rows)
    if args.out:
        args.out.write_text(json.dumps([rows[k] for k in sorted(rows)],indent=2)+"\n")
