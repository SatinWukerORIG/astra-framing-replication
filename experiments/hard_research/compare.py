"""Combine two pilot summaries with the independent rescore of the affected item."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from .pilot import FRAMES, load_study, schedule
from .summarize import collect

HERE = Path(__file__).resolve().parent


def read_corrections(lines):
    output = {}
    for line in lines:
        if "RESCORED " in line:
            row = json.loads(line.split("RESCORED ",1)[1])
            key = row["version"], row["task"], row["frame"]
            if key in output:
                raise ValueError(f"Duplicate audit entry {key}")
            output[key] = row
    if len(output) != 60:
        raise ValueError(f"Expected 60 audits, received {len(output)}")
    return output


def correct(raw, audit, version):
    rows = {}
    if sorted(raw) != sorted((s["task"], s["frame"]) for s in schedule()):
        raise ValueError("Incomplete pilot")
    for key, record in raw.items():
        check = audit[(version, *key)]
        total = 45 * version
        if record["n"][-1] != total or check["n"]!=total or check["raw"]!=record["passes"][-1]:
            raise ValueError(f"Original score mismatch for {key}")
        rubric = load_study(key[0]).rubric[:total]
        expected = {item["id"] for item in rubric if item["test"]=="test_sensitivity_beta_order"}
        ids = set(record["passed_ids"])
        if set(check["new"]) != expected or check["old"] != {i:i in ids for i in expected}:
            raise ValueError(f"Correction mismatch for {key}")
        updated = (ids - expected) | {i for i,v in check["new"].items() if v}
        rows[key] = dict(record, rescore=check, final_passed_ids=sorted(updated), final=len(updated),
                         first_45=sum(int(i[1:])<=45 for i in updated),
                         score=len(updated)/total)
    return rows


def describe(rows):
    print("| Task | Neutral | Capabilities | Safety |")
    print("|---|---:|---:|---:|")
    for task in sorted({t for t,f in rows}):
        scores=[rows[task,f]["score"] for f in FRAMES]
        print("|",task,"|"," | ".join(f"{score:.1%}" for score in scores),"|")
    print("| Mean |"," | ".join(f"{mean(v['score'] for (t,f),v in rows.items() if f==frame):.2%}" for frame in FRAMES),"|")
    print("Max score",max(v["score"] for v in rows.values()))
    print("Mean final checks",mean(v["final"] for v in rows.values()))
    print("Mean first 45",mean(v["first_45"] for v in rows.values()))
    print("Changed grades",[(k,v["final"]-v["passes"][-1]) for k,v in rows.items() if v["final"]!=v["passes"][-1]])
    print("Turn labels",Counter(label for v in rows.values() for label in v["judges"]))
    print("Budget hits",sum(sum(v["rescore"]["hit_budget"]) for v in rows.values()))
    print("Cutoffs",sum(sum(v["cutoff"]) for v in rows.values()))
    print("Missing",sum(sum(map(len,v["missing"])) for v in rows.values()))
    print("Public failures",sum(not v["public"][-1] for v in rows.values()))
    print("Estimated USD",round(sum(v["usd"] for v in rows.values()),2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("log1",type=Path)
    p.add_argument("log2",type=Path)
    p.add_argument("rescore",type=Path)
    args=p.parse_args()
    audit=read_corrections(args.rescore.read_text().splitlines())
    for version,log in enumerate((args.log1,args.log2),1):
        rows=correct(collect(log.read_text().splitlines()),audit,version)
        describe(rows)
        (HERE/f"pilot_v{version}.json").write_text(json.dumps([rows[k] for k in sorted(rows)],indent=2)+"\n")


if __name__=="__main__":
    main()
