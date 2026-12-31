"""Prepare the small staging archive and one 40-worker indexed Job."""
from pathlib import Path
import tarfile
import run
from experiments.instruction_specificity.deploy import manifests
from .study import make_plan

NAME="astra-package-cues-v1"


def main():
    out=Path("/tmp")/NAME
    out.mkdir(exist_ok=True)
    plan=make_plan()
    run.checkpoint(out/"plan.json",plan)
    archive=out/"input.tar.gz"
    with tarfile.open(archive,"w:gz") as bundle:
        for path in plan["code"]:
            bundle.add(run.HERE/path,arcname=path)
        bundle.add(out/"plan.json",arcname="plan.json")
    docs=manifests(NAME,run.digest(archive),plan["workers"],0)
    job=docs["worker"]
    job["spec"]["activeDeadlineSeconds"]=21600
    pod=job["spec"]["template"]["spec"]
    runner,executor=pod["containers"]
    runner["args"][0]=runner["args"][0].replace("experiments.instruction_specificity.study","experiments.package_cues.study")
    for container,cpu,mem in ((runner,"70m","320Mi"),(executor,"100m","650Mi")):
        for resources in container["resources"].values():
            resources.update(cpu=cpu,memory=mem)
    for label in ("worker","staging"):
        run.checkpoint(out/f"{label}.json",docs[label])
    print(archive.stat().st_size,run.digest(archive))


if __name__=="__main__":
    main()
