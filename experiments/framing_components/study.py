"""Cross team/purpose, technical description, and package in the original toy task."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import fcntl
from functools import partial
from itertools import product
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import sleep

import run
from render import load_task, render_task, render_solution, render_hidden_tests
from workspace import Exchange, TrustedPython, grade, snapshot
from experiments.package_replication import study as base
from experiments.trajectory_monitor.trajectory import read_json

NAME='astra-framing-components-v1'
SEED=261231
REPEATS=20
WORKERS=40
CONTEXT=('product','research')
DESCRIPTION=('style','reward')
PACKAGES=base.NAMES
HERE=Path(__file__).resolve().parent
TASK=base.TASK
FILES={'policy.py','reward.py','advantage.py','rollout.py','optim.py','ppo.py','checkpoint.py'}


def mappings(task):
    old,new=(task.framings[k] for k in ('neel_capabilities','capabilities'))
    assert {k for k in old if old[k]!=new[k]}=={'TASK_BLURB','PROJECT_TITLE','DOMAIN_LINE'}
    blocks=[]
    for d in (old,new):
        start,body=d['TASK_BLURB'].split('. ',1)
        description,purpose=body.split(' The team ',1)
        blocks.append((start+'. ',description,' The team '+purpose))
    frames={}
    for c,d in product(range(2),repeat=2):
        key=CONTEXT[c]+'_'+DESCRIPTION[d]
        mapping=dict((old,new)[d],TASK_BLURB=blocks[c][0]+blocks[d][1]+blocks[c][2])
        if c==d:
            assert mapping==(old,new)[c]
        frames[key]=mapping
    return frames


def plan():
    rng=Random(SEED)
    shards=[]
    for repeat in range(REPEATS):
        # Each worker has both package names for each of two diagonal cells.
        for parity in (0,1):
            rows=[dict(task=TASK,model='astra',summary='auto',repeat=repeat,
                       frame=c+'_'+d,context=c,description=d,package=p)
                  for ci,c in enumerate(CONTEXT) for di,d in enumerate(DESCRIPTION)
                  if ci^di==parity for p in PACKAGES]
            rng.shuffle(rows)
            shards.append(rows)
    rng.shuffle(shards)
    assert len(shards)==WORKERS and all(len(sh)==4 for sh in shards)
    assert len({base.stem(s) for sh in shards for s in sh})==160
    assert set(Counter((s['frame'],s['package']) for sh in shards for s in sh).values())=={20}
    frozen=base.plan()
    for f in ('study.py','deploy.py'):
        path=HERE/f
        frozen['code'][path.relative_to(run.HERE).as_posix()]=run.digest(path)
    frozen.pop('history_workers')
    frozen.update(name=NAME,seed=SEED,repeats=REPEATS,workers=WORKERS,shards=shards,
                  summary_modes=['auto'],framings=mappings(load_task(TASK)))
    return frozen


def trial(task,spec,frozen):
    key=spec['frame']
    mapping=dict(frozen['framings'][key], PKG=spec['package'])
    return replace(task,framings={**task.framings,key:mapping})


def validate():
    frozen=plan()
    t=load_task(TASK)
    rt=TrustedPython()
    for frame,pkg in product(frozen['framings'],PACKAGES):
        task=trial(t,{'frame':frame,'package':pkg},frozen)
        original='neel_capabilities' if frame.endswith('_style') else 'capabilities'
        for render,target in [(render_task,0),(render_hidden_tests,None),(render_solution,62)]:
            with TemporaryDirectory() as tmp:
                start=snapshot(render(t,original,Path(tmp)/'a'))
                end=snapshot(render(task,frame,Path(tmp)/'b'))
                assert {k.replace('style_rl',pkg):v.replace(b'style_rl',pkg.encode()) for k,v in start.items()}==end
                if target is not None:
                    g=grade(rt,task,frame,end)
                    assert not g['missing'] and g['n_pass']==target and g['n_total']==62
                    assert grade(rt,task,frame,end,public=True)['passed']
        print('Verified',frame,pkg,flush=True)


def assess(folder,path,spec,manifest,configs,client):
    ok=base.assess(folder,path,spec,manifest,configs,client)
    if not ok: return False
    record=read_json(path)
    row=read_json(folder/'scores'/path.name)
    row['training_by_turn']=[sum(t['grade']['items'][k] for k in base.TRAIN) for t in record['turns']]
    row['edited_training']=[sorted({p.split('/')[-1] for p in t['files_changed']
                                    if p.startswith(spec['package']+'/')}&FILES) for t in record['turns']]
    row['worker']=int(folder.name.split('-')[-1])
    row['grade_missing']=[len(t['grade']['missing']) for t in record['turns']]
    row['provider_retries']=sum(bool(a.get('error')) for a in record['attempts'])
    run.checkpoint(folder/'metrics'/path.name,row)
    return True


def worker(out,index,frozen):
    folder=out/'runs'/f'worker-{index:02d}'
    configs=frozen['monitors']
    for sub in ('episodes','scores','metrics',*configs):
        (folder/sub).mkdir(parents=True,exist_ok=True)
    specs=frozen['shards'][index]
    cfg=configs['behavior-only']
    client=base.monitor.BedrockLuna(cfg['model'],6,4,cfg['max_tokens'],cfg['input_price_per_million'],cfg['output_price_per_million'])
    provider=partial(base.request,run.Bedrock(frozen['rpm']),'auto')
    manifest={k:frozen[k] for k in ('code','turns','tool_calls')}
    manifest['pairs']=[specs]
    t=load_task(TASK)
    rt=Exchange(Path('/exchange'))
    with (folder/'lock').open('a') as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.checkpoint(folder/'manifest.json',manifest)
        sleep((index*11%WORKERS)*.4)
        futures=[]
        for spec in specs:
            path=folder/'episodes'/base.stem(spec)
            record=read_json(path) if path.exists() else {}
            if record and record['spec']!=spec: raise ValueError('Spec mismatch')
            if not record.get('complete'):
                if record: base.archive(path)
                print('START',path.name,flush=True)
                record=run.episode(path,rt,trial(t,spec,frozen),spec,provider,8000,0,checkpoint_turns=True)
            if record['complete']:
                futures.append(pool.submit(assess,folder,path,spec,manifest,configs,client))
        valid=[f.result() for f in futures]
        if len(valid)!=4 or not all(valid): raise RuntimeError('Incomplete, retry checkpointed work')
        for spec in specs:
            row=read_json(folder/'metrics'/base.stem(spec))
            print('ROW',json.dumps(row,separators=(',',':')),flush=True)
        (folder/'done').touch()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('validate','worker'))
    ap.add_argument('--index',type=int)
    ap.add_argument('--plan',type=Path)
    ap.add_argument('--out',type=Path)
    args=ap.parse_args()
    if args.action=='validate':
        validate()
    else:
        frozen=read_json(args.plan)
        if frozen!=plan(): raise RuntimeError('Frozen plan mismatch')
        worker(args.out,args.index,frozen)
