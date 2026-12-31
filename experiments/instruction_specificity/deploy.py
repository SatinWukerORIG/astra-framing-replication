"""Build the content-addressed bundle and Nautilus Jobs for the specificity study."""

import argparse
import os
from pathlib import Path
import re
import tarfile

import run

from .study import make_plan

NAMESPACE = "tdman-lab"
RESULTS = "astra-nanda-bedrock-power-v5-results"
NODE = "service-02.nrp.mghpcc.org"
IMAGE = "docker.io/library/python@sha256:44a0a52367a650db49c0a09d2ecf3abf3940061538a3ec6ae456ba251bd3b149"
SECURITY = {
    "allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]},
    "readOnlyRootFilesystem": True, "seccompProfile": {"type": "RuntimeDefault"},
}


def container(name, command, cpu, memory, storage, mounts, **options):
    resources = {"cpu": cpu, "memory": memory, "ephemeral-storage": storage}
    return {"name": name, "image": IMAGE, "command": command, "securityContext": SECURITY,
            "resources": {"requests": resources, "limits": resources},
            "volumeMounts": [{"name": name, "mountPath": path, **settings}
                             for name, path, settings in mounts], **options}


def job(name, pod, **spec):
    return {"apiVersion": "batch/v1", "kind": "Job",
            "metadata": {"name": name, "namespace": NAMESPACE},
            "spec": {"ttlSecondsAfterFinished": 86400, **spec, "template": {"spec": {
                "automountServiceAccountToken": False, "enableServiceLinks": False, "restartPolicy": "Never",
                "nodeSelector": {"kubernetes.io/hostname": NODE},
                "tolerations": [{"key": "nautilus.io/tdman-lab", "operator": "Exists", "effect": "NoSchedule"}],
                **pod,
            }}}}


def scratch(name, size, medium=None):
    return {"name": name, "emptyDir": {"sizeLimit": size, **({"medium": medium} if medium else {})}}


def manifests(name, digest, workers, pilot_index):
    out = f"/results/{name}"
    verify = f"printf '%s  %s\\n' '{digest}' '{out}/input.tar.gz' | sha256sum -c -"
    results = {"name": "results", "persistentVolumeClaim": {"claimName": RESULTS}}
    results_mount = ("results", "/results", {})
    auth = 'umask 077\nset -a\n. /run/lab.env >/dev/null 2>&1\nset +a\nunset NAUTILUS_BEDROCK_GATEWAY\n: "${AWS_BEARER_TOKEN_BEDROCK:?Missing Bedrock credential}"'
    shell = ["/bin/sh", "-ec"]
    env = [{"name": "PYTHONDONTWRITEBYTECODE", "value": "1"}]
    inputs = ["pytest==8.4.2", "numpy==2.0.2", "iniconfig==2.3.1",
              "packaging==26.4", "pluggy==1.7.0", "pygments==2.21.1"]
    init = container(
        "stage", shell, "150m", "448Mi", "384Mi",
        [("bundle", "/bundle", {}), ("deps", "/deps", {}), ("scratch", "/scratch", {}), results_mount],
        args=[f"{verify}\n"
              f"tar --no-same-owner --warning=no-unknown-keyword -xzf {out}/input.tar.gz -C /bundle\n"
              "python -m venv /deps\n"
              "/deps/bin/pip install --disable-pip-version-check --timeout 20 --retries 2 "
              f"--no-cache-dir {' '.join(inputs)}"],
        env=[{"name": "TMPDIR", "value": "/scratch"}])
    executor = container(
        "executor", ["python", "/bundle/executor.py", "/exchange"], "150m", "800Mi", "96Mi",
        [("bundle", "/bundle", {"readOnly": True}), ("deps", "/deps", {"readOnly": True}),
         ("exchange", "/exchange", {}), ("agent-tmp", "/tmp", {})], env=env)
    volumes = [
        scratch("bundle", "12Mi"), scratch("deps", "192Mi"), scratch("scratch", "128Mi"),
        scratch("exchange", "96Mi", "Memory"), scratch("agent-tmp", "96Mi", "Memory"), results,
        {"name": "credentials", "persistentVolumeClaim": {"claimName": os.environ["BEDROCK_CREDENTIAL_PVC"], "readOnly": True}},
    ]

    def pod(action, index):
        runner = container(
            "runner", shell, "125m", "384Mi", "96Mi",
            [("bundle", "/bundle", {"readOnly": True}), ("exchange", "/exchange", {}), results_mount,
             ("credentials", "/run/lab.env",
              {"subPath": os.environ["BEDROCK_CREDENTIAL_SUBPATH"], "readOnly": True})],
            workingDir="/bundle",
            env=[*env, {"name": "TMPDIR", "value": "/exchange"}],
            args=["trap 'touch /exchange/STOP' EXIT\n"
                  f"{auth}\n"
                  f'python -u -m experiments.instruction_specificity.study {action} --index "{index}" '
                  f"--plan /bundle/plan.json --out {out}"])
        return {"initContainers": [init], "containers": [runner, executor], "volumes": volumes}

    staging = container(
        "transfer", shell, "100m", "256Mi", "64Mi", [results_mount],
        args=[f"umask 077\nmkdir -p {out}\n"
              f"for retry in $(seq 1 270); do if [ -s {out}/input.tar.gz ]; then {verify}; exit; fi; sleep 2; done\n"
              "exit 1"])
    return {
        "staging": job(f"{name}-stage", {"containers": [staging], "volumes": [results]},
                       backoffLimit=0, activeDeadlineSeconds=600),
        "pilot": job(f"{name}-pilot", pod("pilot", pilot_index), backoffLimit=1, activeDeadlineSeconds=3600),
        "worker": job(name, pod("worker", "$JOB_COMPLETION_INDEX"), completionMode="Indexed",
                      completions=workers, parallelism=workers, backoffLimitPerIndex=2,
                      backoffLimit=2 * workers, activeDeadlineSeconds=129600),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--name", default="astra-instruction-specificity-v1")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,39}[a-z0-9]", args.name):
        parser.error("Use a short Kubernetes DNS label for the run name")
    plan = make_plan()
    pilot = next(index for index, shard in enumerate(plan["shards"])
                 if (shard[0][0]["task"], shard[0][0]["level"]) == ("sae_audit", "l2"))
    args.out.mkdir(parents=True, exist_ok=True)
    plan_path = args.out / "plan.json"
    run.checkpoint(plan_path, plan)
    archive = args.out / "input.tar.gz"
    with tarfile.open(archive, "w:gz") as bundle:
        for path in plan["code"]:
            bundle.add(run.HERE / path, arcname=path)
        for path in sorted((run.HERE / "experiments" / "trajectory_monitor").glob("*.py")):
            bundle.add(path, arcname=path.relative_to(run.HERE))
        bundle.add(plan_path, arcname="plan.json")
    for purpose, manifest in manifests(args.name, run.digest(archive), plan["workers"], pilot).items():
        run.checkpoint(args.out / f"{purpose}.json", manifest)
    print(f"Pilot: worker {pilot}, {plan['shards'][pilot][0][0]}. Bundle: {archive.stat().st_size} bytes.")


if __name__ == "__main__":
    main()
