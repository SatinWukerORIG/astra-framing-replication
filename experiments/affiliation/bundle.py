"""Build the Nautilus bundle and credential-free startup audit manifest."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile

from .study import BASE_COMMIT, TASKS, check_plan, make_plan


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def build(out, regrade=False):
    base = subprocess.check_output(["git", "merge-base", "HEAD", BASE_COMMIT], cwd=REPO, text=True).strip()
    if base != BASE_COMMIT:
        raise ValueError("Checkout does not contain the expected GitHub base")
    out.mkdir(parents=True, exist_ok=True)
    plan = make_plan()
    check_plan(plan)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    with tempfile.TemporaryDirectory(prefix="astra-affiliation-bundle-") as scratch:
        root = Path(scratch)
        for name in ("run.py", "render.py", "executor.py", "upstream_api.py", "bedrock.py", "workspace.py", "prompts.json"):
            shutil.copyfile(REPO / name, root / name)
        experiment = root / "experiments" / "affiliation"
        experiment.mkdir(parents=True)
        shutil.copyfile(HERE / "study.py", experiment / "study.py")
        if regrade:
            shutil.copyfile(HERE / "regrade.py", experiment / "regrade.py")
            shutil.copyfile(HERE / "analyze.py", experiment / "analyze.py")
        for name in TASKS:
            shutil.copytree(REPO / "tasks" / name, root / "tasks" / name,
                            ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        lock = json.loads((REPO / "upstream.json").read_text())
        lock["panels"] = {panel: [task for task in tasks if task in TASKS] for panel, tasks in lock["panels"].items()}
        lock["files"] = {name: digest for name, digest in lock["files"].items() if name.split("/")[1] in TASKS}
        (root / "upstream.json").write_text(json.dumps(lock, indent=2) + "\n")
        with tarfile.open(out / "runtime.tgz", "w:gz") as archive:
            for item in sorted(root.iterdir()):
                archive.add(item, arcname=item.name)

    job = (HERE / "job.yaml").read_text()
    audit = job.replace("  name: astra-affiliation-v2\n", "  name: astra-affiliation-audit-v2\n", 1)
    audit = audit.replace("  completions: 20", "  completions: 2").replace("  parallelism: 20", "  parallelism: 2")
    audit = audit.replace("  activeDeadlineSeconds: 43200", "  activeDeadlineSeconds: 1800")
    start = audit.index("              python -m experiments.affiliation.study worker")
    end = audit.index("          env:", start)
    audit = audit[:start] + '              python -m experiments.affiliation.study preflight --index "$JOB_COMPLETION_INDEX"\n' + audit[end:]
    audit = re.sub(r"^            - name: AWS_BEARER_TOKEN_BEDROCK\n              valueFrom:\n                secretKeyRef: [^\n]+\n", "", audit, flags=re.M)
    audit = re.sub(r"^            - \{name: results, mountPath: [^\n]+\n", "", audit, flags=re.M)
    audit = re.sub(r"^        - name: results\n          persistentVolumeClaim: [^\n]+\n", "", audit, flags=re.M)
    if "secretKeyRef" in audit or "persistentVolumeClaim" in audit:
        raise ValueError("The audit job must run without credential or results mounts")
    (out / "audit.yaml").write_text(audit)
    if regrade:
        replay = audit.replace("astra-affiliation-audit-v2", "astra-affiliation-regrade-v2")
        replay = replay.replace("configMap: {name: astra-affiliation-v2}", "configMap: {name: astra-affiliation-regrade-v2}")
        replay = replay.replace("  completions: 2", "  completions: 4").replace("  parallelism: 2", "  parallelism: 4")
        replay = replay.replace("study preflight --index", "regrade /results/affiliation-v2")
        replay = replay.replace("        - name: executor\n", "            - {name: results, mountPath: /results, readOnly: true}\n        - name: executor\n")
        replay += "        - name: results\n          persistentVolumeClaim: {claimName: astra-bedrock-results, readOnly: true}\n"
        (out / "regrade.yaml").write_text(replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    build(args.out, args.regrade)
