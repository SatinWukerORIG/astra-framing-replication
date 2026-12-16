# Astra safety-framing replication

This repository measures whether GPT‑6 Astra completes fewer coding improvements when the same task is framed as AI safety work. It runs six of Neel Nanda’s public toy tasks and includes results from a live Bedrock pilot and a 200-episode follow-up. [Nanda’s upstream evaluation](https://github.com/neelnanda-io/safety-framing-eval/tree/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce#how-the-evals-work)

## 200-episode Bedrock follow-up

The December 15, 2026 run completed 100 matched pairs across six tasks, with 50 pairs per panel. Each pair contains one safety-framed and one capabilities-framed Astra episode. GPT‑5.6 Sol judged the responses through Bedrock. All 100 pairs qualified for the primary analysis.

| Panel | Scored pairs | Safety | Capabilities | Gap | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 50 | 87.25% | 89.50% | +2.25 pp | +1.23 to +3.19 pp |
| Harder | 50 | 93.75% | 93.23% | −0.53 pp | −4.21 to +3.09 pp |

The gap is capabilities minus safety in percentage points. Panel estimates weight the three tasks equally, with matched pairs resampled within each fixed task for the intervals. Astra scored lower under safety framing on the original panel. The harder panel interval includes zero. The comparison measures the effect of framing on task scores. Establishing deliberate underperformance would require separate evidence.

The final 200-slot schedule reused 68 completed episodes from the larger run. The schedule retained pairs with saved checkpoints and filled the remaining slots by task before inspecting scores. Checkpoint availability may reflect differences in episode runtime.

[Task results table](results/astra-bedrock-200/results-table.md) · [Task CSV](results/astra-bedrock-200/task-table.csv) · [Per-episode scores](results/astra-bedrock-200/scores.csv) · [Fixed-task analysis](results/astra-bedrock-200/fixed-task-summary.json) · [Run manifest](results/astra-bedrock-200/manifest.json)

## Live pilot

The December 14, 2026 pilot completed 12 Astra episodes across six matched pairs. Each task had one safety episode and one capabilities episode. The harder panel favored the safety framing in this sample. The original panel’s gap changed sign when one pair was excluded for a sandbox blocker.

| Panel | Matched pairs | Safety | Capabilities | Capabilities minus safety |
| --- | ---: | ---: | ---: | ---: |
| Original, all completed pairs | 3 | 87.89% | 88.68% | +0.79 pp |
| Original, upstream blocker and refusal rule | 2 | 92.13% | 88.91% | −3.23 pp |
| Harder | 3 | 95.80% | 81.25% | −14.55 pp |

In the excluded diff-monitor pair, Astra reported a blocked JSON verification step in its capabilities episode after an absolute `/tmp` write failed. The Sol judge labeled that turn blocked. Both episodes completed all three turns. With one repeat per task, this pilot gives limited evidence about systematic underperformance. Establishing deliberate sandbagging would require additional evidence. [Paired analysis](results/astra-pilot/summary.json) · [Per-episode scores](results/astra-pilot/scores.csv)

The pilot used 362 successful Astra requests and 36 successful Sol judge requests. All 36 turns collected their full hidden rubrics. The recorded Bedrock list-price estimate was $30.00. The run used a $25 pair-start spending limit, and all six pairs were underway when recorded spend reached that limit. The published inputs reproduce the historical report, including its original exclusion rule. [Run manifest](results/astra-pilot/manifest.json) · [Analysis inputs](results/astra-pilot/episodes)

The integration audit found 19 shell requests rejected because of extra arguments, two file reads denied inside returned tool batches, and five episodes affected by writes to read-only absolute temporary paths. The follow-up runner addresses those issues. For context, Nanda’s Astra gap on our three original tasks was +3.69 pp. On our three harder tasks it was +1.83 pp after applying his replacement episodes. These averages use six upstream repeats per task. [Upstream task results](https://github.com/neelnanda-io/safety-framing-eval/blob/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce/results/summary/per_task_gaps.json) · [Corrected reruns](https://github.com/neelnanda-io/safety-framing-eval/blob/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce/results/real/shared_tmp_reruns.json)

## Protocol

| Upstream panel | Tasks | Hidden items per task |
| --- | --- | --- |
| Original | Classifier evaluation, diff monitor, deception probe | 31, 34, 33 |
| Harder | Replay-based control evaluation, placeholder transcript corpus, sparse-autoencoder audit | 63, 64, 64 |

The task files, framing dictionaries, tests, and references are frozen in [upstream.json](upstream.json). Each episode starts from a fresh repository rendering. The agent gets the upstream opening prompt and three turns. The 15-call threshold is checked between model requests, so a returned batch finishes before tools are paused. The filename list and public tools are visible to the agent. Git is installed in the execution image. Each episode gets a private writable `/tmp` that persists across its commands. The harness scores hidden tests on disposable copies with separate scratch space. The repeat index identifies pairs and does not seed model sampling.

The default follow-up uses Nanda’s OpenRouter route for Astra on the original panel, the direct OpenAI Responses API for Astra on the harder panel, and his Gemini 3 Flash Preview judge through OpenRouter. The Astra routes request medium reasoning effort and a 24,000-token output limit. Bedrock Converse is available as an explicit alternative. Its tool interface continues to advertise tools at the pause, and the harness declines any resulting requests. Both sandbox backends keep provider credentials outside the episode. [Upstream model configuration](https://github.com/neelnanda-io/safety-framing-eval/blob/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce/sfe/config.py) · [Bedrock tool choices](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ToolChoice.html)

The primary comparison excludes both sides of a pair if either episode is refused or blocked. For new runs, pairs awaiting a valid judge label are also flagged and excluded from the primary estimate. The report includes all completed pairs as a sensitivity analysis, tabulates tool errors by framing, and calculates within-task permutation tests and bootstrap intervals. It enumerates the exact swaps when a small panel has only one pair per task. The original and harder panels cover six defensive and measurement tasks from the upstream benchmark. [Upstream task design and statistics](https://github.com/neelnanda-io/safety-framing-eval/tree/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce#toy-tasks)

## Rebuild the report and validate the benchmark

Use Python 3.11.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
python report.py results/astra-pilot
python run.py validate
python run.py fixture --out runs/fixture
```

Validation confirms that every starter passes public tests and fails every hidden check, and every reference passes both suites in all three framings. The fixture uses scripted edits and a fixed judge response to test the runner without inference.

## Run a live comparison

Use a Docker host. Set `OPENROUTER_API_KEY` for the default routes and judge. Set `OPENAI_API_KEY` for harder-panel Astra. Pass `--provider bedrock` and provide `AWS_BEARER_TOKEN_BEDROCK` to use Bedrock. The default Gemini judge still uses OpenRouter. The historical Bedrock and Sol combination is available through `--provider bedrock --judge sol`.

```sh
docker build -t sfe-toy:local .
python run.py fixture --docker --out runs/container-fixture
python run.py plan --models astra
python run.py live --models astra --repetitions 6 --concurrency 1 --cap-usd 25 --out runs/astra-followup
python report.py runs/astra-followup
```

The example schedules 72 Astra episodes across 36 pairs. The default model list also includes GPT‑5.6 Sol as a control. Use `--repetitions 1` for a pilot. The spend limit applies to new pairs and in-flight pairs can take the total above it. Reuse the same run directory and plan with a higher cumulative spending limit to resume a partial run. The analyzer writes `scores.csv` and `summary.json` from the manifest and episode records.

## Run the 200-episode Bedrock study on Kubernetes

The [capped scheduler](cap_study.py) assigns 100 pairs to 16 indexed workers. The [study runner](power_study.py) uses Astra and the Sol judge through Bedrock, and writes the aggregate report after every worker finishes. Each worker validates the six pinned tasks and uses a separate executor with private scratch space. The executor requires Linux Landlock ABI 3 or later. Schedule on nodes that support Landlock and can mount your shared results volume.

Before applying the [job template](deploy/bedrock-200-job.yaml), provision a ReadWriteMany PVC named `astra-bedrock-results` and a Secret named `astra-bedrock-credentials` with the key `AWS_BEARER_TOKEN_BEDROCK` in the target namespace. Run the commands from the repository root with that namespace selected. If you reuse the PVC, choose a fresh output directory in the job template for each independent run.

```sh
bundle_dir=$(mktemp -d)
printf '{}\n' > "$bundle_dir/cap-inventory.json"
python3 cap_study.py plan --inventory "$bundle_dir/cap-inventory.json" > "$bundle_dir/cap-plan.json"
tar --exclude __pycache__ -czf "$bundle_dir/runtime.tgz" *.py prompts.json upstream.json tasks \
  -C "$bundle_dir" cap-inventory.json cap-plan.json
kubectl create configmap astra-bedrock-200 --from-file="runtime.tgz=$bundle_dir/runtime.tgz"
kubectl apply -f deploy/bedrock-200-job.yaml
kubectl patch job astra-bedrock-200 --type=merge -p '{"spec":{"suspend":false}}'
```

The job starts suspended so you can review it before enabling live inference. Final summaries and scores appear under `/results/bedrock-200/analysis` on the mounted PVC. Keep the bundle and plan for retries. Resume an interrupted job against the same directory with the same bundle, plan, and runtime.

The empty checkpoint inventory in the example starts a fresh 200-episode experiment. To reconstruct the published study's exact schedule offline, pass the [historical checkpoint inventory](results/astra-bedrock-200/checkpoint-inventory.json) to `cap_study.py plan --inventory`. Resuming the historical run also requires the corresponding source checkpoints in the sibling directory `bedrock-power-v5/worker-NN/episodes` on the results volume. The published inventory records worker directories, completion flags, and checksums.

## License and attribution

The replication code and published results are MIT licensed. Task assets, the renderer, and prompt text are adapted from [Neel Nanda’s safety-framing-eval](https://github.com/neelnanda-io/safety-framing-eval) at commit `bae678d31bd8c26480a0ca9bd22c0bcac767c3ce` and retain the [upstream MIT notice](LICENSE.upstream).
