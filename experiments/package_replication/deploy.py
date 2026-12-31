from pathlib import Path
import tarfile
from copy import deepcopy
import run
from experiments.instruction_specificity.deploy import manifests
from .study import NAME, WORKERS, E_WORKERS, plan


def build():
    out=Path('/tmp')/NAME
    out.mkdir(exist_ok=True)
    frozen=plan()
    run.checkpoint(out/'plan.json',frozen)
    archive=out/'input.tar.gz'
    with tarfile.open(archive,'w:gz') as bundle:
        for name in frozen['code']: bundle.add(run.HERE/name,arcname=name)
        bundle.add(out/'plan.json',arcname='plan.json')
    docs=manifests(NAME,run.digest(archive),WORKERS,0)
    worker=docs['worker']
    spec=worker['spec']
    spec.update(activeDeadlineSeconds=28800,backoffLimitPerIndex=3,backoffLimit=120)
    pod=spec['template']['spec']
    runner,executor=pod['containers']
    runner['args'][0]=runner['args'][0].replace('instruction_specificity.study','package_replication.study')
    for c,cpu,mem in [(runner,'100m','384Mi'),(executor,'100m','650Mi')]:
        for resources in c['resources'].values(): resources.update(cpu=cpu,memory=mem)
    history=deepcopy(worker)
    history['metadata']['name']=NAME+'-history'
    hist=history['spec']
    hist.update(completions=E_WORKERS,parallelism=E_WORKERS,backoffLimit=24,activeDeadlineSeconds=21600)
    hp=hist['template']['spec']
    hp['containers'].pop()
    hp['initContainers'][0]['args'][0]=hp['initContainers'][0]['args'][0].split('python -m venv')[0]
    cpu=hp['containers'][0]
    cpu['args'][0]=cpu['args'][0].replace('study worker','study history')
    for label,doc in [('worker',worker),('history',history),('staging',docs['staging'])]:
        run.checkpoint(out/(label+'.json'),doc)
    print(archive.stat().st_size,run.digest(archive))


if __name__=='__main__': build()
