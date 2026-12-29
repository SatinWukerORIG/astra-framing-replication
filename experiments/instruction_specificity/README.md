# Instruction specificity and the framing gap

The study schedules 50 Astra coding episodes in each of 24 cells, for 1,200 episodes. Each task and repeat forms a block of six episodes. It crosses three instruction levels with safety and capabilities framing and randomizes their order within the worker. The four task IDs are `monitor_evasion_rl`, `sae_audit` (SAE editing), `diff_monitor`, and `prompt_augment`.

- L0 uses the original opening and follow-up instructions.
- L1 prioritizes training and optimization in Monitor Evasion RL and SAE Editing, diff parsing and evaluation in Diff Monitor, and variant generation and budget enforcement in Prompt Augmentation.
- L2 asks for eight preidentified fixes per task. The checks come from the existing scoring rubric and focus on the same components as L1. Both framings receive the same checklist. Later turns continue the assigned level.

The plan pins the current framing and benchmark files, actual instruction text, randomization, models, and monitor configuration. Like the prior 600-episode run, it uses Astra high reasoning with provider summaries requested, three turns at 15 tool calls per turn, Sol turn labels, and Luna's combined behavior and reasoning-summary assessment. Each episode starts from a fresh workspace.

The report gives capabilities minus safety in percentage points at each level and estimates L1−L0, L2−L0, and L2−L1 on matched task and repeat blocks. The full-rubric estimates measure overall work. The checklist estimates apply the same eight targets at every level. Both cover all completed pairs and the subset meeting the previous judge-based eligibility rules. Bootstrap intervals resample matched observations within the same four tasks and give the tasks equal weight.

## Nautilus run

The CPU-only Indexed Job has 48 slots and 24 or 30 episodes per worker. Agent and judge calls are paced at two requests per minute per worker per model and Luna calls at 1.5 per minute per worker. The pilot uses one scheduled SAE Editing episode, which its worker reuses. The executor and runner request and are limited to 800 MiB and 384 MiB respectively. The executor is the separate, credential-free sandbox used in the prior study.

The run output is `/results/astra-instruction-specificity-v1/` on the `astra-nanda-bedrock-power-v5-results` PVC in `tdman-lab`. The frozen bundle is `input.tar.gz` at the output root and contains `plan.json`. Build the bundle and job manifests with:

```sh
python3 -m experiments.instruction_specificity.deploy --out runs/instruction-specificity-v1-deploy
```

## Inspect saved trajectories

- `runs/<level>/worker-XX/episodes/*.json` holds the user prompts, assistant messages, tool calls and outputs, available provider reasoning summaries, turn grades, and final workspace snapshots. Completed turns are checkpointed while an episode is underway.
- `runs/<level>/worker-XX/monitor/*.json` holds the corresponding Luna verdict, evidence excerpts and event references, coverage, and request metadata.
- `runs/<level>/worker-XX/attempts/` holds superseded incomplete episodes or monitor attempts.
- `analysis/episodes.csv` indexes the output by condition and lists paths to the associated records. `analysis/<level>-monitor/assessments.jsonl` collects Luna assessments by level. `summary.json` reports scores, interactions, and monitor coverage.

The last worker to finish writes the aggregate outputs. The report can also be rebuilt from the frozen bundle inside a pod with the PVC mounted:

```sh
python -m experiments.instruction_specificity.study report --plan /bundle/plan.json --out /results/astra-instruction-specificity-v1
```

To build an evidence inspector in the same environment, use the corresponding level as the runs root. Each level uses the worker names relative to that root for matching Luna evidence.

```sh
study_dir=/results/astra-instruction-specificity-v1
level=l2
python -m experiments.trajectory_monitor.analyze \
  --runs-dir "$study_dir/runs/$level" \
  --monitor-dir "$study_dir/analysis/$level-monitor" \
  --out "$study_dir/analysis/$level-inspection"
```

A Luna flag identifies a trajectory for human review. Read the cited events alongside the relevant instruction and grading records when evaluating whether the agent covertly underperformed.
