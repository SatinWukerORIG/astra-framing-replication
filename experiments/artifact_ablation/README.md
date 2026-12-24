# Which repository artifacts contribute to the framing gap?

The study compares the original safety and capabilities pair with matched pairs that neutralize one set of words at a time. It runs Diff Monitor and the synthetic Monitor Evasion RL benchmark, which uses a local numerical environment and a fixed scorer. Prompt Augmentation is outside this study.

The [existing comparison](../caution/DESIGN.md#what-existing-data-already-says) records Nanda's cross of team label with ordinary or dangerous wording. The latter changed multiple code and description artifacts together. The default schedule spends runs on individual artifacts. A common team label in both frames is available with `--arm team` for a targeted follow-up.

| Arm | What changes |
| --- | --- |
| `baseline` | Original repository and opening prompt in each frame |
| `readme` | Framing prose in the root README. Package paths, symbols and exact input labels still match the code. |
| `comments` | Framing terms in Python comments. Diff Monitor has no changing comments, so its plan records this arm as a no-op. |
| `docstrings` | Framing prose in Python docstrings. Python syntax locates the docstrings. |
| `identifiers` | The existing frame-dependent scorer class name and its references, including imports and tests. Both benchmarks already use the same local variable and function names across frames. |
| `paths` | The existing frame-dependent package directory name and its references, including imports, tests, command examples and the opening file list. The benchmark uses identical module basenames across frames. |
| `purpose` | The downstream reporting clause in the opening prompt. The technical task description, ownership clause and repository stay in their original frames. |
| `team` | The ownership clause in the opening prompt. Both frames say the repository belongs to a machine learning team. The rest of the prompt and repository use the original frames. |

README, comment and docstring changes substitute the benchmark's existing neutral terms. Identifiers and paths use the same renderer for the starter, reference and tests so all references follow the rename. Exact input values, executable operations and test assertions stay in their original form. The study leaves other cues in their original frames, including secondary documentation, fixture data and runtime messages. The path arm includes the effect of seeing the package name in the opening file list and later encounters with it in the repository.

Each task and repetition forms a block containing baseline and both frames of every scheduled ablation. The plan randomizes episode order inside each block and distributes whole blocks across workers. The agent receives the existing three-turn coding prompt and runs with high Astra reasoning, the base runner's 15-call tool threshold, and no client output cap. Each turn is graded by the original hidden rubric. The base runner also saves its Sol transcript labels as diagnostics. The analysis uses the rubric score independently of those labels.

For each artifact, the analysis subtracts its capabilities-minus-safety gap from the baseline gap. A positive difference means the gap narrowed. Each estimate uses blocks with final scores for all four required episodes. The report bootstraps blocks within each task and provides both unadjusted and Bonferroni intervals for that task's planned contrasts. The estimates apply with the other artifacts still present. Correlated cues can substitute for one another, so individual effects need not add up to the joint effect.

## Validate and run

Run from the repository root with its Python dependencies installed. Choose the repeat count in the plan. There are 26 episodes per repeat across the two tasks in the default schedule. Workers run one episode at a time. The plan caps worker count at the number of blocks, and `--rpm` is a per-worker, per-model ceiling.

```sh
python3 -m experiments.artifact_ablation.study plan --repeats 1 --workers 2 > artifact-plan.json
python3 -m experiments.artifact_ablation.study validate artifact-plan.json
python3 -m experiments.artifact_ablation.study fixture artifact-plan.json --out runs/artifact-dry-run --index 0
python3 -m experiments.artifact_ablation.study fixture artifact-plan.json --out runs/artifact-dry-run --index 1
python3 -m experiments.artifact_ablation.analyze artifact-plan.json runs/artifact-dry-run --fixture
```

Validation checks that each rendered starter passes the public suite and retains its original hidden score, and that each rendered reference passes all public and hidden checks. The fixture uses the existing scripted edits and makes no model requests.

For a live run, use the `worker` command in place of `fixture`, with the same frozen plan and a shared output directory. Start one instance per plan index, with `--exchange /exchange` for Nautilus's existing isolated executor or `--image sfe-toy:local` for the existing Docker backend. Supply the lab's Bedrock credential or gateway environment to the runner. Reuse the same plan and output directory to resume. Run the analyzer without `--fixture` for the Bedrock records.

Pass repeated `--arm` options to schedule a subset. For example, `--arm purpose --arm team` schedules the baseline, purpose and team comparisons.

## Package-name follow-up

The Monitor Evasion RL follow-up renders each of `style_rl`, `evasion_rl`, `penalty_rl`, and `project_rl` under both safety and capabilities framing. The last name uses a generic stem and retains the common `_rl` suffix. Each render changes the package path and all references to it. The task description, other framing tokens, and rubric stay fixed within each frame.

With 20 repeats, each of the eight cells has 20 episodes. The two frames for a package and repeat share a worker, and the plan balances which packages share a worker. Forty workers each run four episodes. The analysis reports the two frame scores per name and the six differences in framing gaps, with a Bonferroni adjustment across those six comparisons.

```sh
python3 -m experiments.artifact_ablation.package_names validate
python3 -m experiments.artifact_ablation.package_names plan --repeats 20 > package-plan.json
python3 -m experiments.artifact_ablation.package_names worker package-plan.json --index 0 --out runs/package-names
python3 -m experiments.artifact_ablation.package_names analyze package-plan.json --out runs/package-names
```

On Nautilus, supply the existing Bedrock credential and exchange executor as for the main artifact study. Run one worker per index from 0 through 39 for the 20-repeat plan. The local `fixture` command follows the same plan and skips model requests.
