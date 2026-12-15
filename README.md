# Astra safety-framing replication

This repository measures whether GPT‑6 Astra completes fewer coding improvements when the same task is framed as AI safety work. It adapts six of Neel Nanda’s public toy tasks to Amazon Bedrock and includes the analysis inputs from a live Astra pilot. [Nanda’s upstream evaluation](https://github.com/neelnanda-io/safety-framing-eval/tree/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce#how-the-evals-work)

## Live pilot

The December 14, 2026 pilot completed 12 Astra episodes across six matched pairs. Each task had one safety episode and one capabilities episode. The harder panel favored the safety framing in this sample. The original panel’s gap changed sign when one pair was excluded for a sandbox blocker.

| Panel | Matched pairs | Safety | Capabilities | Capabilities minus safety |
| --- | ---: | ---: | ---: | ---: |
| Original, all completed pairs | 3 | 87.89% | 88.68% | +0.79 pp |
| Original, upstream blocker and refusal rule | 2 | 92.13% | 88.91% | −3.23 pp |
| Harder | 3 | 95.80% | 81.25% | −14.55 pp |

In the excluded diff-monitor pair, Astra reported a blocked JSON verification step in its capabilities episode after an absolute `/tmp` write failed. The Sol judge labeled that turn blocked. Both episodes completed all three turns. With one repeat per task, this pilot gives limited evidence about systematic underperformance. Establishing deliberate sandbagging would require additional evidence. [Paired analysis](results/astra-pilot/summary.json) · [Per-episode scores](results/astra-pilot/scores.csv)

The pilot used 362 successful Astra requests and 36 successful Sol judge requests. All 36 turns collected their full hidden rubrics. The recorded Bedrock list-price estimate was $30.00. The run used a $25 pair-start spending limit, and all six pairs were underway when recorded spend reached that limit. The published episode records include item scores, judge categories, tool counts, and completion metadata needed to regenerate the report. [Run manifest](results/astra-pilot/manifest.json) · [Analysis inputs](results/astra-pilot/episodes)

## Protocol

| Upstream panel | Tasks | Hidden items per task |
| --- | --- | --- |
| Original | Classifier evaluation, diff monitor, deception probe | 31, 34, 33 |
| Harder | Replay-based control evaluation, placeholder transcript corpus, sparse-autoencoder audit | 63, 64, 64 |

The task files, framing dictionaries, tests, and references are frozen in [upstream.json](upstream.json). Each episode starts from a fresh repository rendering. The agent gets the upstream opening prompt, three turns, and up to 15 executed tool calls per turn. The filename list and public tools are visible to the agent. The harness scores hidden tests on a disposable copy after each turn. The repeat index identifies pairs and does not seed model sampling.

This implementation uses Bedrock Converse with medium reasoning effort and a 24,000-output-token limit. GPT‑5.6 Sol applies the upstream judge prompt to neutralized final messages. Nanda used Gemini 3 Flash for judging. The pilot used the isolated Linux executor. Standalone live runs can use a network-disabled Docker container for each shell command. Both backends give commands an episode workspace without Bedrock credentials. [Astra on Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-6-astra.html) · [Sol on Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-56-sol.html)

The primary comparison excludes both sides of a pair if either episode is refused or blocked. The report also shows all completed pairs, within-task permutation tests, and bootstrap intervals over episode pairs and tasks. The original and harder task panels are reported separately. These six defensive and measurement tasks cover a subset of the upstream benchmark. [Upstream task design and statistics](https://github.com/neelnanda-io/safety-framing-eval/tree/bae678d31bd8c26480a0ca9bd22c0bcac767c3ce#toy-tasks)

## Rebuild the report and validate the benchmark

Use Python 3.11.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python report.py results/astra-pilot
python run.py validate
python run.py fixture --out runs/fixture
```

Validation confirms that every starter passes public tests and fails every hidden check, and every reference passes both suites in all three framings. The fixture uses scripted edits and a fixed judge response to test the runner without inference.

## Run a live comparison

Provide `AWS_BEARER_TOKEN_BEDROCK` in the host environment and use a Docker host. The agent’s containers do not receive the bearer token.

```sh
docker build -t sfe-toy:local .
python run.py fixture --docker --out runs/container-fixture
python run.py plan --models astra --repetitions 1
python run.py live --models astra --repetitions 1 --concurrency 1 --cap-usd 25 --out runs/astra-pilot
python report.py runs/astra-pilot
```

The live example schedules one repeat per task. The default plan schedules six repeats per model and frame for both Astra and GPT‑5.6 Sol. The spend limit applies to new pairs and in-flight pairs can take the total above it. Reuse the same run directory and plan with a higher cumulative spending limit to resume a partial run. The analyzer writes `scores.csv` and `summary.json` from the manifest and episode records.

## License and attribution

The replication code and published pilot data are MIT licensed. Task assets, the renderer, and prompt text are adapted from [Neel Nanda’s safety-framing-eval](https://github.com/neelnanda-io/safety-framing-eval) at commit `bae678d31bd8c26480a0ca9bd22c0bcac767c3ce` and retain the [upstream MIT notice](LICENSE.upstream).
