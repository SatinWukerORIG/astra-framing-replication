"""One independent, resumable Astra episode per indexed worker."""
import argparse
import fcntl
from functools import partial
import inspect
import json
from pathlib import Path
import random

import run
from render import Task, check_task, render_solution, render_task
from tempfile import TemporaryDirectory
from workspace import Exchange

ROOT = Path(__file__).resolve().parent
FRAMES = ('neutral','capabilities','safety')


def load_study(name):
    folder = ROOT / "tasks" / name
    task = Task(name, folder, json.loads((folder / "task.json").read_text()),
                {f.stem:json.loads(f.read_text()) for f in (folder / "framings").glob("*.json")})
    check_task(task)
    return task


def schedule():
    rows = [dict(task=p.parent.name, model="astra", frame=f, repeat=0)
            for p in sorted((ROOT / 'tasks').glob('*/task.json')) for f in FRAMES]
    if len(rows) != 30:
        raise ValueError("Expected exactly 30 cells")
    random.Random(261229).shuffle(rows)
    return rows


def request(provider, model, body, journal):
    if model == "judge":
        return provider("sol", body, journal)
    payload = {k:v for k,v in body.items() if k != "inferenceConfig"}
    payload["messages"] = [{"role":m["role"],"content":m["content"]}
                           for m in body["messages"] if m["content"]]
    payload["additionalModelRequestFields"] = {"reasoning":{"effort":"high","summary":"auto"}}
    raw = provider(model, payload, journal)
    summaries = [b.get("reasoningContent",{}).get("reasoningText",{}).get("text")
                 for b in raw["output"]["message"]["content"]]
    raw["reasoning_details"] = [{"type":"reasoning.summary","summary":s} for s in summaries if s]
    if len(journal)==1:
        print("Astra response received",flush=True)
    return raw


def compact(record):
    turns = record["turns"]
    return dict(spec=record['spec'], complete=record["complete"],
                passes=[t["grade"]["n_pass"] for t in turns],
                n=[t["grade"]["n_total"] for t in turns],
                missing=[t["grade"]["missing"] for t in turns],
                public=[t["public_tests"]["passed"] for t in turns],
                cutoff=[t["cutoff"] for t in turns],
                calls=[t["n_tool_calls"] for t in turns],
                judges=[t["judge"]["category"] for t in turns],
                passed_ids=[i for i,v in turns[-1]["grade"]["items"].items() if v] if turns else [],
                retries=sum("error" in x for x in record["attempts"]), usd=record["usd"])


def validate_environment(runtime, task, frame):
    for renderer, expected in ((render_task,0), (render_solution,len(task.rubric))):
        with TemporaryDirectory(dir=runtime.scratch) as temp:
            files = run.snapshot(renderer(task, frame, Path(temp)/"workspace"))
        result = run.grade(runtime, task, frame, files)
        if result["missing"] or result["n_pass"] != expected:
            raise RuntimeError(f"Invalid grading environment: {result['n_pass']} expected {expected}, missing {result['missing']}")
    print("Verified starter and reference in executor",flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    spec=schedule()[args.index]
    task=load_study(spec["task"])
    folder=args.out/"runs"/f"worker-{args.index:02d}"
    (folder/"episodes").mkdir(parents=True,exist_ok=True)
    path=folder/"episodes"/(run.episode_key(spec)+".json")
    with (folder/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        record=json.loads(path.read_text()) if path.exists() else {}
        if record and record["spec"]!=spec:
            raise ValueError("Schedule mismatch")
        if not record.get("complete"):
            if record:
                path.rename(folder/f"attempt-{len(list(folder.glob('attempt-*.json')))}.json")
            print("Starting",spec,flush=True)
            run.checkpoint(folder/"manifest.json",dict(pairs=[[spec]],turns=run.TURNS,tool_calls=run.CALLS,
                           model=run.PROFILES["astra"][0],effort="high",max_tokens=None,frame=spec["frame"]))
            options = {"checkpoint_turns":True} if "checkpoint_turns" in inspect.signature(run.episode).parameters else {}
            runtime=Exchange(Path('/exchange'))
            validate_environment(runtime,task,spec["frame"])
            record=run.episode(path,runtime,task,spec,
                               partial(request,run.Bedrock(5)),8000,0,**options)
        result=compact(record)
        run.checkpoint(folder/'result.json',result)
        print("PILOT_RESULT", json.dumps(result),flush=True)
        if not record["complete"] or result["missing"][-1]:
            raise RuntimeError("Episode or rubric incomplete")


if __name__=="__main__":
    main()
