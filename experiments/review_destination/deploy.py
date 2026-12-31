from pathlib import Path
import tarfile
import run
from experiments.instruction_specificity.deploy import manifests
from .study import NAME, WORKERS, plan

def build():
    output=Path('/tmp')/NAME
    output.mkdir(exist_ok=True)
    frozen=plan()
    run.checkpoint(output/'plan.json',frozen)
    archive=output/'input.tar.gz'
    with tarfile.open(archive,'w:gz') as bundle:
        for name in frozen['code']:
            bundle.add(run.HERE/name,arcname=name)
        bundle.add(output/'plan.json',arcname='plan.json')
    docs=manifests(NAME,run.digest(archive),WORKERS,0)
    spec=docs['worker']['spec']
    spec.update(activeDeadlineSeconds=43200,backoffLimitPerIndex=3,backoffLimit=120)
    runner,executor=spec['template']['spec']['containers']
    runner['args'][0]=runner['args'][0].replace('instruction_specificity.study','review_destination.study')
    for c,cpu,mem in [(runner,'100m','384Mi'),(executor,'100m','650Mi')]:
        for resources in c['resources'].values(): resources.update(cpu=cpu,memory=mem)
    for label in ('worker','staging'):
        run.checkpoint(output/(label+'.json'),docs[label])
    print(archive.stat().st_size,run.digest(archive))

if __name__=='__main__': build()
