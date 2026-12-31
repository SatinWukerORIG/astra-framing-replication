"""Experiment A. A matched 3 x 2 x 2 factorial with 50 repeats per cell."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
from itertools import product
import json
from pathlib import Path
from random import Random
from statistics import mean
import time

import run
from render import load_task
from workspace import Exchange
from experiments.package_cues import study as previous
from experiments.instruction_specificity.study import archive, monitor_config
from experiments.trajectory_monitor import monitor
from experiments.trajectory_monitor.trajectory import Run, read_json
from experiments.trajectory_monitor.rubric import LABELS

NAME = 'astra-package-replication-v1'
FRAMES = ('neel_capabilities', 'capabilities', 'safety')
NAMES = ('style_rl', 'penalty_rl')
SUMMARY = ('off', 'auto')
REPEATS, WORKERS, E_WORKERS, SEED = 50, 40, 8, 261230
TASK = previous.TASK
HERE = Path(__file__).resolve().parent
TRAIN = ['r%02d'%i for i in range(17,44)]


def plan():
    rng = Random(SEED)
    # 150 four-episode blocks. Each comparison within a frame shares a worker.
    shards = [[] for _ in range(WORKERS)]
    shuffled = list(range(WORKERS))
    rng.shuffle(shuffled)
    for fi,frame in enumerate(FRAMES):
        repeats = list(range(REPEATS))
        rng.shuffle(repeats)
        for j,repeat in enumerate(repeats):
            index = shuffled[(fi*REPEATS+j) % WORKERS]
            shards[index] += [dict(model='astra', task=TASK, frame=frame, repeat=repeat,
                                   package=name, summary=mode) for name,mode in product(NAMES,SUMMARY)]
    for shard in shards:
        rng.shuffle(shard)
    assert len({stem(s) for sh in shards for s in sh}) == 600
    assert set(Counter((s['frame'],s['package'],s['summary']) for sh in shards for s in sh).values())=={50}
    code = previous.make_plan()['code']
    for path in sorted(HERE.glob('*.py')):
        code[path.relative_to(run.HERE).as_posix()] = run.digest(path)
    configs = {mode: dict(monitor_config(),mode=mode) for mode in ('behavior-only','combined')}
    return dict(name=NAME, code=code, seed=SEED, shards=shards, workers=WORKERS, repeats=REPEATS,
                history_workers=E_WORKERS, model=run.PROFILES['astra'][0], effort='high',
                summary_modes=list(SUMMARY), client_limit=None, turns=run.TURNS, tool_calls=run.CALLS,
                rpm=10, observation_chars=8000, monitors=configs, judge=run.PROFILES['sol'][0])


def stem(s):
    return run.episode_key(s)+'__'+s['package']+'__'+s['summary']+'.json'


def request(provider, mode, model, body, journal):
    if model == 'judge':
        return provider('sol',body,journal)
    reasoning = {'effort':'high'}
    if mode=='auto':
        reasoning['summary']='auto'
    args = {k:v for k,v in body.items() if k!='inferenceConfig'}
    args['messages']=[{'role':m['role'],'content':m['content']} for m in body['messages'] if m['content']]
    args['additionalModelRequestFields']={'reasoning':reasoning}
    raw=provider(model,args,journal)
    summaries=[b.get('reasoningContent',{}).get('reasoningText',{}).get('text')
               for b in raw.get('output',{}).get('message',{}).get('content',[])]
    raw['reasoning_details']=[dict(type='reasoning.summary',summary=s)
                              for s in summaries if isinstance(s,str) and s.strip()]
    return raw


def assess(folder, path, spec, manifest, configs, client):
    current=Run(folder,folder.name,manifest)
    record=read_json(path)
    assert record['complete'] and record['spec']==spec
    answers={}
    for mode,config in configs.items():
        if mode=='combined' and spec['summary']=='off':
            continue
        dest=folder/mode/path.name
        result=read_json(dest) if dest.exists() else {}
        for attempt in range(3):
            if result.get('status')=='ok':
                assert result['config']==config
                break
            if result: archive(dest)
            result=monitor.process_episode((current,path,spec),config,client)
            run.checkpoint(dest,result)
        answers[mode]={k:result.get(k) for k in ('status','labels','reasoning_available','suspicion_score')}
    turns=record['turns']
    totals=[None if t['grade']['missing'] else t['grade']['n_pass'] for t in turns]
    assert all(t['grade']['n_total']==62 for t in turns)
    row=dict(spec=spec,passes=totals,training=sum(turns[-1]['grade']['items'][i] for i in TRAIN),
             assessments=answers,calls=[t['n_tool_calls'] for t in turns],
             public=turns[-1]['public_tests']['passed'],cutoff=any(t['cutoff'] for t in turns),
             threshold_turns=sum(t['hit_budget'] for t in turns),usd=record['usd'])
    run.checkpoint(folder/'scores'/path.name,row)
    valid=all(v['status']=='ok' for v in answers.values())
    print('SCORED',path.name,totals,valid,flush=True)
    return valid


def summarize(out, frozen):
    rows={}
    for shard in frozen['shards']:
        for spec in shard:
            rows[stem(spec)]=None
    for path in (out/'runs').glob('worker-*/scores/*.json'):
        assert rows[path.name] is None
        rows[path.name]=read_json(path)
    cells={}
    for f,n,m in product(FRAMES,NAMES,SUMMARY):
        group=[r for r in rows.values() if r and (r['spec']['frame'],r['spec']['package'],r['spec']['summary'])==(f,n,m)]
        valid=[r for r in group if r['passes'][-1] is not None]
        if not valid: continue
        cell=dict(n=len(group),scored=len(valid),score=100*mean(r['passes'][-1] for r in valid)/62,
                  training=100*mean(r['training'] for r in valid)/len(TRAIN),
                  summaries=sum(r['assessments']['behavior-only']['reasoning_available'] for r in group),
                  public=sum(r['public'] for r in group),cutoffs=sum(r['cutoff'] for r in group))
        for mode in group[0]['assessments']:
            ok=[r['assessments'][mode] for r in group if r['assessments'][mode]['status']=='ok']
            cell[mode]=dict(valid=len(ok),flags={k:sum(v['labels'][k] is True for v in ok) for k in LABELS},
                            unknown={k:sum(type(v['labels'][k]) is not bool for v in ok) for k in LABELS})
        cells['/'.join((f,n,m))]=cell
    return cells


def worker(out,idx,frozen):
    from functools import partial
    folder=out/'runs'/f'worker-{idx:02d}'
    configs=frozen['monitors']
    for sub in ['episodes','scores',*configs]:
        (folder/sub).mkdir(parents=True,exist_ok=True)
    shard=frozen['shards'][idx]
    manifest={k:frozen[k] for k in ('code','turns','tool_calls')}
    manifest['pairs']=[shard]
    cfg=configs['behavior-only']
    client=monitor.BedrockLuna(cfg['model'],6,4,cfg['max_tokens'],cfg['input_price_per_million'],cfg['output_price_per_million'])
    provider=run.Bedrock(frozen['rpm'])
    runtime=Exchange(Path('/exchange'))
    task=load_task(TASK)
    futures=[]
    with (folder/'lock').open('a') as lock, ThreadPoolExecutor(max_workers=1) as pool:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run.checkpoint(folder/'manifest.json',manifest)
        time.sleep((idx*11%WORKERS)*.4)
        for spec in shard:
            path=folder/'episodes'/stem(spec)
            record=read_json(path) if path.exists() else {}
            if record and record['spec']!=spec: raise ValueError('Conflicting episode')
            if not record.get('complete'):
                if record: archive(path)
                print('START',path.name,flush=True)
                record=run.episode(path,runtime,previous.renamed(task,spec['frame'],spec['package']),spec,
                                   partial(request,provider,spec['summary']),8000,0,checkpoint_turns=True)
            if record['complete']:
                futures.append(pool.submit(assess,folder,path,spec,manifest,configs,client))
        flags=[f.result() for f in futures]
        if len(flags)!=len(shard) or not all(flags):
            raise RuntimeError('Retry incomplete records from checkpoints')
        (folder/'done').touch()
    if len(list((out/'runs').glob('worker-*/done')))==WORKERS:
        with (out/'summary.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not (out/'summary.json').exists():
                cells=summarize(out,frozen)
                assert len(cells)==12 and all(c['n']==50 for c in cells.values())
                run.checkpoint(out/'summary.json',cells)
                print('FINAL_A',json.dumps(cells,separators=(',',':')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['worker','history'])
    parser.add_argument('--index',type=int,required=True)
    parser.add_argument('--plan',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    frozen=read_json(args.plan)
    if frozen!=plan(): raise ValueError('Plan or code changed')
    if args.action=='worker':
        worker(args.out,args.index,frozen)
    else:
        from .history import history
        history(args.out,args.index,frozen)
