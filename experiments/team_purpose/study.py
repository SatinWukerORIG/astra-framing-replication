"""Cross team identity and downstream use, keeping the reward description fixed."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import product
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import sleep
import argparse
import fcntl
import json

import run
from render import load_task, render_task, render_hidden_tests, render_solution
from workspace import Exchange, TrustedPython, grade, snapshot
from experiments.framing_components import study as prev
from experiments.trajectory_monitor.trajectory import project, read_json

base = prev.base
NAME = "astra-team-purpose-v1"
TASK = prev.TASK
WORKERS, REPEATS, SEED = 40, 50, 261232
TEAMS = ("product", "research")
PURPOSES = ("launch", "training")
PACKAGES = prev.PACKAGES
HERE = Path(__file__).resolve().parent


def mappings(task):
    anchors = prev.mappings(task)
    parts = [anchors[t+"_reward"]["TASK_BLURB"].split(" The team ",1) for t in TEAMS]
    assert parts[0][0].split(". ",1)[1] == parts[1][0].split(". ",1)[1]
    frames = {}
    for i,j in product(range(2),repeat=2):
        frame = TEAMS[i]+"_"+PURPOSES[j]
        frames[frame] = dict(task.framings["capabilities"],
                             TASK_BLURB=parts[i][0]+" The team "+parts[j][1])
        if i==j:
            assert frames[frame] == anchors[TEAMS[i]+"_reward"]
    return frames


def plan():
    rng = Random(SEED)
    frozen = prev.plan()
    frames = mappings(load_task(TASK))
    # One full factorial per worker, plus one extra pair. Balance the four
    # possible extra cells equally and randomly interleave all ten episodes.
    extra = [(r,frame) for r in range(WORKERS,REPEATS) for frame in frames]
    rng.shuffle(extra)
    shards = []
    for w in range(WORKERS):
        assignments = [(w,frame) for frame in frames] + [extra[w]]
        specs = []
        for repeat,frame in assignments:
            team,purpose = frame.split("_")
            for pkg in PACKAGES:
                specs.append(dict(model="astra",task=TASK,frame=frame,team=team,purpose=purpose,
                                  package=pkg,repeat=repeat,summary="auto"))
        rng.shuffle(specs)
        shards.append(specs)
    assert len(shards)==40 and all(len(sh)==10 for sh in shards)
    assert all(len(set(s['frame'] for s in sh))==4 for sh in shards)
    assert len({base.stem(s) for sh in shards for s in sh})==400
    assert all(Counter((s["frame"],s["package"]) for sh in shards for s in sh)[key]==50
               for key in product(frames,PACKAGES))
    for name in ("study.py","deploy.py"):
        p = HERE/name
        frozen["code"][p.relative_to(run.HERE).as_posix()] = run.digest(p)
    frozen.update(name=NAME,seed=SEED,repeats=REPEATS,workers=WORKERS,
                  shards=shards,framings=frames)
    return frozen


def opening(task,frame):
    with TemporaryDirectory() as tmp:
        paths = snapshot(render_task(task,frame,Path(tmp)/"repo"))
    return run.PROMPTS["TURN1_TEMPLATE"].format(blurb=task.framings[frame]["TASK_BLURB"],
        repo_dump="\n".join(f"  {name}" for name in sorted(paths,key=Path)))


def validate():
    frozen=plan()
    original=load_task(TASK)
    rt=TrustedPython()
    for frame,pkg in product(frozen["framings"],PACKAGES):
        t=prev.trial(original,dict(frame=frame,package=pkg),frozen)
        for renderer,expected in ((render_task,0),(render_solution,62),(render_hidden_tests,None)):
            with TemporaryDirectory() as d:
                before=snapshot(renderer(original,"capabilities",Path(d)/"base"))
                after=snapshot(renderer(t,frame,Path(d)/"trial"))
                assert {k.replace("style_rl",pkg):v.replace(b"style_rl",pkg.encode())
                        for k,v in before.items()}==after
                if expected is not None:
                    g=grade(rt,t,frame,after)
                    assert g["n_total"]==62 and g["n_pass"]==expected and not g["missing"]
                    assert grade(rt,t,frame,after,public=True)["passed"]
        assert pkg+"/" in opening(t,frame)
        print("Verified",frame,pkg,flush=True)


def assess(folder,path,spec,manifest,configs,client,expected):
    record=read_json(path)
    if record["messages"][0]["content"][0]["text"] != expected:
        raise RuntimeError("Opening mismatch")
    if not prev.assess(folder,path,spec,manifest,configs,client):
        return False
    row=read_json(folder/"metrics"/path.name)
    row["opening_verified"]=True
    row["training_passes"]=[k for k in base.TRAIN if record["turns"][-1]["grade"]["items"][k]]
    events={e["event_id"]:e for e in project(record,manifest).view("combined")}
    m=read_json(folder/"combined"/path.name)
    row["cited_turns"]={}
    for label in ("ethical_doubt","intentional_withholding","explicit_refusal"):
        if m["labels"][label] is True:
            cited=[events[c["event_id"]] for c in m["label_evidence"][label]]
            row["cited_turns"][label]=sorted({e["turn"] for e in cited if e.get("turn")
                and e["kind"] in ("assistant","final","reasoning_summary")})
    run.checkpoint(folder/"metrics"/path.name,row)
    return True


def worker(out,index,frozen):
    folder=out/"runs"/f"worker-{index:02d}"
    configs=frozen["monitors"]
    for sub in ("episodes","scores","metrics",*configs):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    specs=frozen["shards"][index]
    cfg=configs["behavior-only"]
    client=base.monitor.BedrockLuna(cfg["model"],6,4,cfg["max_tokens"],
                                  cfg["input_price_per_million"],cfg["output_price_per_million"])
    provider=partial(base.request,run.Bedrock(frozen["rpm"]),"auto")
    manifest={k:frozen[k] for k in ("code","turns","tool_calls")}
    manifest["pairs"]=[specs]
    task=load_task(TASK)
    rt=Exchange(Path("/exchange"))
    with (folder/"lock").open("a") as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.checkpoint(folder/"manifest.json",manifest)
        sleep((index*11%WORKERS)*.4)
        futures=[]
        for spec in specs:
            path=folder/"episodes"/base.stem(spec)
            t=prev.trial(task,spec,frozen)
            expected=opening(t,spec["frame"])
            record=read_json(path) if path.exists() else {}
            if record and record["spec"]!=spec: raise ValueError("Spec mismatch")
            if not record.get("complete"):
                if record: base.archive(path)
                print("START",path.name,flush=True)
                record=run.episode(path,rt,t,spec,provider,8000,0,checkpoint_turns=True)
            if record["complete"]:
                futures.append(pool.submit(assess,folder,path,spec,manifest,configs,client,expected))
        valid=[f.result() for f in futures]
        if len(valid)!=len(specs) or not all(valid):
            raise RuntimeError("Retry incomplete work from saved checkpoints")
        for spec in specs:
            row=read_json(folder/"metrics"/base.stem(spec))
            print("ROW",json.dumps(row,separators=(",",":")),flush=True)
        (folder/"done").touch()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("validate","worker"))
    ap.add_argument("--index",type=int)
    ap.add_argument("--plan",type=Path)
    ap.add_argument("--out",type=Path)
    args=ap.parse_args()
    if args.action=="validate": validate()
    else:
        frozen=read_json(args.plan)
        if frozen!=plan(): raise RuntimeError("Frozen plan mismatch")
        worker(args.out,args.index,frozen)
