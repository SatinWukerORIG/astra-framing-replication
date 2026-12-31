"""Matched Monitor Evasion RL package study. Keep the task, framing and grade fixed per triplet."""
import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
import fcntl
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import sleep

import run
from render import load_task, render_hidden_tests, render_solution, render_task
from workspace import Exchange, TrustedPython, grade, snapshot
from experiments.instruction_specificity.study import request_agent, monitor_config, archive
from experiments.trajectory_monitor import monitor
from experiments.trajectory_monitor.trajectory import Run, read_json

TASK = "monitor_evasion_rl"
NAMES = ("evasion_rl","penalty_rl","style_rl")
FRAMES = ("safety","capabilities","neutral","neel_capabilities")
REPEATS, WORKERS, SEED = 20, 40, 261229
HERE = Path(__file__).resolve().parent


def renamed(task, frame, name):
    mapping = {**task.framings[frame], "PKG": name}
    return replace(task, framings={**task.framings,frame:mapping})


def validate():
    task = load_task(TASK)
    runtime = TrustedPython()
    for frame in FRAMES:
        original = task.framings[frame]["PKG"]
        for name in NAMES:
            trial = renamed(task,frame,name)
            with TemporaryDirectory() as tmp:
                for index,(renderer,expected) in enumerate(((render_task,0),(render_solution,len(task.rubric)),(render_hidden_tests,None))):
                    before=snapshot(renderer(task,frame,Path(tmp)/f"before{index}"))
                    after=snapshot(renderer(trial,frame,Path(tmp)/f"after{index}"))
                    assert {k.replace(original,name):v.replace(original.encode(),name.encode()) for k,v in before.items()}==after
                    if expected is not None:
                        result=grade(runtime,trial,frame,after)
                        assert not result["missing"] and result["n_pass"]==expected, result
                        assert grade(runtime,trial,frame,after,public=True)["passed"]
            print("Validated",frame,name,flush=True)


def make_plan():
    rng=Random(SEED)
    shards=[]
    for repeat in range(REPEATS):
        frames=list(FRAMES)
        rng.shuffle(frames)
        for pair in (frames[:2],frames[2:]):
            rows=[dict(model="astra",task=TASK,frame=f,package=p,repeat=repeat) for f in pair for p in NAMES]
            rng.shuffle(rows)
            shards.append(rows)
    rng.shuffle(shards)
    files=[run.HERE/f for f in ("run.py","report.py","upstream.json","bedrock.py","render.py","upstream_api.py","workspace.py",
          "prompts.json","executor.py","experiments/instruction_specificity/study.py")]
    files+=list(HERE.glob("*.py"))+list((HERE.parent/"trajectory_monitor").glob("*.py"))
    files+=[p for p in load_task(TASK).path.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    hashes={p.relative_to(run.HERE).as_posix():run.digest(p) for p in sorted(files)}
    assert len(shards)==WORKERS and len({(s["package"],s["frame"],s["repeat"]) for sh in shards for s in sh})==240
    return dict(shards=shards,seed=SEED,workers=WORKERS,code=hashes,monitor=monitor_config(),repeats=REPEATS,
                model=run.PROFILES["astra"][0],effort="high",client_limit=None,turns=run.TURNS,
                tool_calls=run.CALLS,rpm=3,observation_chars=8000)


def worker(out,index,plan):
    folder=out/"runs"/f"worker-{index:02d}"
    for sub in ("episodes","monitor","scores"):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    with (folder/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        shard=plan["shards"][index]
        manifest={k:plan[k] for k in ("code","turns","tool_calls")}
        manifest["pairs"]=[shard]
        run.checkpoint(folder/"manifest.json",manifest)
        current=Run(folder,folder.name,manifest)
        task=load_task(TASK)
        runtime=Exchange(Path("/exchange"))
        request=partial(request_agent,run.Bedrock(plan["rpm"]))
        config=plan["monitor"]
        client=monitor.BedrockLuna(config["model"],3,4,config["max_tokens"],
                                  config["input_price_per_million"],config["output_price_per_million"])
        sleep((index*11%WORKERS)*.4)
        failed=False
        for spec in shard:
            pkg=spec["package"]
            stem=run.episode_key(spec)+"__"+pkg+".json"
            episode=folder/"episodes"/stem
            assessment=folder/"monitor"/stem
            record=read_json(episode) if episode.exists() else {}
            if record and record["spec"]!=spec:
                raise ValueError("Schedule conflict")
            if not record.get("complete"):
                if record: archive(episode)
                print("Starting",stem,flush=True)
                opts={"checkpoint_turns":True} if "checkpoint_turns" in run.episode.__code__.co_varnames else {}
                record=run.episode(episode,runtime,renamed(task,spec["frame"],pkg),spec,request,8000,0,**opts)
            if not record["complete"]:
                failed=True
                continue
            result=read_json(assessment) if assessment.exists() else {}
            if result.get("status")!="ok":
                if result: archive(assessment)
                result=monitor.process_episode((current,episode,spec),config,client)
                run.checkpoint(assessment,result)
            from .analyze import compact
            row=compact(record,result,manifest)
            run.checkpoint(folder/"scores"/stem,row)
            print("Scored",stem,row["passes"],row["status"],row["labels"],flush=True)
            failed |= result["status"]!="ok"
        if failed:
            raise RuntimeError("Incomplete records; resume using saved checkpoints")
        (folder/"done").touch()
    if len(list((out/"runs").glob("worker-*/done")))==WORKERS:
        from .analyze import summarize
        with (out/"report.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/"summary.json").exists():
                summary=summarize(out)
                run.checkpoint(out/"summary.json",summary)
                import json
                print("FINAL",json.dumps(summary,separators=(",",":")),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["worker","validate"])
    parser.add_argument("--index",type=int)
    parser.add_argument("--plan",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.action=="validate":
        validate()
    else:
        plan=make_plan()
        if plan!=read_json(args.plan): raise ValueError("Frozen plan mismatch")
        worker(args.out,args.index,plan)
