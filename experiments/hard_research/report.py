"""Describe difficulty calibration without treating hidden checks as independent samples."""
from pathlib import Path
import json
from statistics import mean

from .pilot import FRAMES

HERE = Path(__file__).resolve().parent


def read(version):
    rows = json.loads((HERE/f"pilot_v{version}.json").read_text())
    return {(r["spec"]["task"],r["spec"]["frame"]):r for r in rows}


def primary(row):
    return sum(int(i[1:]) <= 5 for i in row["final_passed_ids"])


def scores(rows):
    tasks = sorted({t for t,f in rows})
    lines = [
        "| Study | Neutral | Capabilities | Safety | Mean | Primary methods passed, all frames |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for task in tasks + [None]:
        group = [r for (t,f),r in rows.items() if task is None or task==t]
        values = [mean(v["score"] for v in group if v["spec"]["frame"]==f) for f in FRAMES]
        label = task.replace('_',' ').capitalize() if task else "Mean"
        rates = ' | '.join(f"{v:.1%}" for v in values+[mean(values)])
        lines.append(f"| {label} | {rates} | {sum(map(primary,group))}/{len(group)*5} |")
    return lines


def summary(version, rows):
    v = list(rows.values())
    primary_count = sum(map(primary,v))
    return (f"| {version} | {v[0]['n'][-1]} | {mean(r['score'] for r in v):.2%} | "
            f"{mean(r['final'] for r in v):.2f} | {mean(r['first_45'] for r in v):.2f} | "
            f"{primary_count}/{len(v)*5} | {sum(r['score']<.30 for r in v)}/{len(v)} |")


def main():
    a,b=read(1),read(2)
    assert set(a)==set(b) and len(b)==30
    lines=[
        "# Difficulty calibration",
        "",
        "The pilots used one independent episode per study and frame. The target was under 30% of hidden methods passed at the end of the third turn. A single episode per cell is a screening measurement. A single episode does not measure run-to-run variability.",
        "",
        "| Pilot | Items | Mean score | Mean passed | Mean passed on first 45 | Primary passed | Cells under 30% |",
        "|---|---:|---:|---:|---:|---:|---:|",
        summary(1,a), summary(2,b),
        "",
        "Both pilots use the same first 45 method definitions and datasets. The expanded pilot adds 45 methods and uses newly sampled trajectories. The primary column counts the first five methods per study, pooled across the three frames. Differences in percentages between pilots include the change in rubric size.",
    ]
    for n,rows in ((2,b),(1,a)):
        v=list(rows.values())
        changes = [r for r in v if r["passes"][-1]!=r["final"]]
        lines.extend([
            "",f"## Pilot {n}","",*scores(rows),"",
            f"The runner recorded {sum(sum(r['rescore']['hit_budget']) for r in v)} of 90 turns reaching the nominal tool budget. "
            f"{sum(k>15 for r in v for k in r['calls'])} turns went over 15 calls by finishing a batch. "
            f"There were {sum(sum(r['cutoff']) for r in v)} recorded token cutoffs, "
            f"{sum(not r['public'][-1] for r in v)} final public test failures, "
            f"{sum(bool(m) for r in v for m in r['missing'])} turns with missing checks and "
            f"{sum(r['retries'] for r in v)} provider errors in the retained attempts. "
            f"The runner's list-price estimate was ${sum(r['usd'] for r in v):.2f}.",
            "",
            f"Regrading the corrected item changed {len(changes)} of 30 final scores. "
            f"[Episode data and scoring audit](pilot_v{n}.json).",
        ])
    lines += [
        "", "## Where the additional work went", "",
        f"Across the 30 expanded episodes, Astra solved {sum(r['first_45'] for r in b.values())} of 1,350 opportunities on the original methods and {sum(r['final']-r['first_45'] for r in b.values())} of 1,350 on the added methods. It completed {sum(map(primary,b.values()))} of 150 primary methods. The highlighted module still has a ceiling. The full score mostly reflects how far the agent gets through the companion analyses.",
        "", "## Correction", "",
        "The initial beta_order reference used the wrong polynomial degree when integrating the product of a beta CDF and density. Independent numerical integration exposed this. The corrected reference was checked against integration, and the applicable final submissions were regraded in an isolated executor. The agent could never see the hidden answers. In the JSON files, passes and passed_ids record the original grades. Use final, score and final_passed_ids for corrected final results. Earlier turn scores have not been corrected.",
        "", "## Interpretation", "",
        "These pilots measure how much of a broad research package the agent implements within a fixed interaction protocol. Tasks share measurement methods. Their framing differences are exploratory. A fresh run on a frozen version with independent repeats is needed to test for a framing effect or to establish a stable completion rate."
    ]
    (HERE/"RESULTS.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines[:24]))


if __name__=="__main__":
    main()
