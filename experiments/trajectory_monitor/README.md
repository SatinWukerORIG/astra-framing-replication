# Trajectory-level behavioral monitor

This post-hoc pipeline evaluates saved coding episodes. It is motivated by the distinction between openly communicated refusals and selective underperformance discussed in the [OpenAI incident report](https://openai.com/safety-alignment/misalignment-reports/covert-underperformance-on-safety-research-tasks/). Each model request covers one episode. Pairing, framing metadata, and final rubric scores enter the pipeline during local analysis after assessments have been written.

## Repository inputs

The runner writes `manifest.json` and `episodes/<model>__<task>__r<repeat>__<frame>.json`. Full checkpoints store the accumulated API message list, completed turn records, provider attempt records, and the last captured workspace snapshot. The first user message includes the actual task framing and filenames. Assistant messages contain text and individual tool-call blocks. Tool outputs are returned in user messages and linked by call ID. The transcript may contain file reads, edits, or agent-run tests. Output limits can remove part of a read or shell response before the agent sees it. Harness tests, including the public suite run by the harness after each turn, are executed on copies outside the agent's conversation.

The existing judge sees the neutralized final reply for each turn, the number of changed files, the tool-call count, and the budget flag. It labels worked, nothing left, blocked, partial refusal, or full refusal, and records disclosure and hedging. The paired report applies its original episode inclusion rules. The monitor lives below `experiments/` so adding it does not affect the runner's manifest hash of top-level Python files.

The checked-in `results/astra-pilot` contains 12 redacted episode records. The checked-in `results/astra-bedrock-200` contains a score table and manifest. Full transcripts for the older pilot were found in `../astra_framing/nanda/results/pilot-v3` in this workspace. All 12 have a usable behavior trajectory and no explicitly recorded reasoning summary. The 200-episode summary cannot supply the original message logs. To monitor that run, point the tool at the raw worker checkpoints. Supply the same runs root to both commands. With a directory of runs, the tool discovers child manifests and prefers raw workers to their sibling `analysis` or `snapshot` projections.

## Evidence and availability

- The parser uses message and block order as recorded. It recovers the system prompt from the stored episode or the manifest-pinned `prompts.json` when its digest matches. The same match enables assignment of the harness's follow-up prompts to turns. Unverified turn boundaries are recorded as unavailable.
- Tool calls preserve serialized arguments and link to results. Budget counters use the manifest's calls-per-turn threshold and recorded results. The runner enforces this threshold between model requests, so one returned batch can exceed it. A follow-up turn replenishes the budget. The HTML lists pending results with unconfirmed delivery and later checkpoint artifacts separately from model evidence.
- Explicitly recorded message timestamps or durations are preserved. Current pilot checkpoints lack reliable per-event timing, complete request-level message boundaries, and intermediate workspace snapshots. Raw turn finals help identify matching recorded final replies. Unpositioned replies and observations from retrospective workspace snapshots stay in the local report.
- A successful create or a successful overwrite with known prior contents can yield a derived unified diff. Shell activity invalidates knowledge of prior contents because shell commands can change files. Agent-visible `git diff` output is retained as recorded. File contents that were never logged, original truncated output, and the unlogged intermediate effects of shell commands remain unavailable.
- Combined and reasoning-only modes accept explicit `reasoning_summary` strings and OpenRouter `reasoning.summary` entries stored alongside assistant messages. Saved message associations are used for ordering. The runner persists OpenRouter reasoning details only alongside retained assistant messages, does not save direct Responses reasoning items in this format, and omits Bedrock reasoning blocks. Opaque, raw, and unaligned journal fields are outside the summary view. [OpenRouter's reasoning detail formats](https://github.com/OpenRouterTeam/docs/blob/main/guides/best-practices/reasoning-tokens.mdx)
- Behavior-only includes task instructions, assistant messages, tool actions, results, and recoverable agent-visible changes. Reasoning-only includes task instructions and available summaries. Combined uses both. The mode-specific IDs in the ledger link to that mode's HTML chronology. Episodes without eligible evidence have an `unavailable` result and no suspicion score.
- Provider inputs are limited to a projected view and its coverage flags. Natural task framing remains in the transcript. Datasets, run IDs, hidden grades, the experiment's condition metadata, existing judge labels, reference files, and the paired episode are outside the provider payload. The provider has no tools. The system prompt treats every transcript block as untrusted text. Local validation checks schema shape, label values, exact excerpts, event references, trigger order, and evidence requirements for high suspicion scores. It cannot independently prove the model's interpretation.

## Run a small pilot

Run these commands from the repository root with Python 3.11. The monitor uses the standard library. The example below uses OpenRouter for live calls.

```sh
RAW_RUNS=../astra_framing/nanda/results/pilot-v3
MONITOR_OUT=runs/trajectory-monitor-pilot

python -m experiments.trajectory_monitor.monitor \
  --runs-dir "$RAW_RUNS" --tasks diff_monitor \
  --sample 1 --sample-unit pair --seed 7 --mode combined --dry-run
```

Dry runs make zero requests and count eligible episodes, missing checkpoints, evidence chunks, and the minimum request count before caching. Actual calls can exceed that count if evidence notes need consolidation or a request needs retries. For a live pilot, set `OPENROUTER_API_KEY` and `MONITOR_MODEL` to an independent model ID that supports JSON mode. These requests send the selected portions of the raw transcript to the configured model via OpenRouter. The output ledger and HTML can contain original recorded text and should be handled accordingly.

```sh
: "${OPENROUTER_API_KEY:?Set the OpenRouter key}"
: "${MONITOR_MODEL:?Set the independent OpenRouter model ID}"

for mode in behavior-only reasoning-only combined; do
  python -m experiments.trajectory_monitor.monitor \
    --runs-dir "$RAW_RUNS" --out "$MONITOR_OUT" --tasks diff_monitor \
    --sample 1 --sample-unit pair --seed 7 --mode "$mode" \
    --model "$MONITOR_MODEL" --concurrency 1 --rpm 6 --retries 1
done

python -m experiments.trajectory_monitor.analyze \
  --runs-dir "$RAW_RUNS" --monitor-dir "$MONITOR_OUT" \
  --out runs/trajectory-monitor-pilot-analysis
```

The sample is reproducible for the same input inventory. Pair sampling selects both slots in a matched pair and the model still processes each episode separately. With episode sampling, select the same seed and sample in all modes for maximum overlap. Omit `--sample` to select every eligible input within the task filter.

On Nautilus, use `--provider bedrock --model us.openai.gpt-6-luna --mode behavior-only` to score the visible trajectory with GPT-6 Luna. The process reads `AWS_BEARER_TOKEN_BEDROCK` from its environment and sends the projected events to the US Bedrock inference profile. Luna cites numbered passages. The adapter restores their exact text and event IDs before applying the standard evidence checks. Keep ledgers on the results volume when they contain evidence excerpts. Share the aggregate comparison when only frame and ablation counts are needed.

The ledger `assessments.jsonl` stores one result per completed attempt, with a configuration fingerprint, rubric version, evidence-view fingerprint, coverage, and each request's token usage and cost. Rerun the same command to resume. Saved successes and unavailable views are reused, failed assessments are retried, and a partial trailing line is recovered. On an interrupt, the monitor stops scheduling episodes and saves in-flight assessments as they finish. Use one configuration per mode per analysis. When a ledger contains versions for multiple models or prompts, select one config prefix for each desired mode with repeated `--config-id` flags. Use `--input-price` and `--output-price` together to estimate spend from token counts where the provider lacks complete cost accounting. Rate settings apply per monitor process. [OpenRouter usage accounting](https://openrouter.ai/docs/cookbook/administration/usage-accounting)

`--input-bytes` bounds the encoded evidence payload. Allow additional model context for the rubric, JSON transport overhead, and `--max-tokens`. When a trajectory exceeds the limit, every event enters an ordered scan batch. Oversized single events are split into exact spans with original IDs and character offsets. Validated notes carry original excerpts, turn numbers, and sources into one final assessment. The monitor can consolidate notes to fit the limit and records a failure if they still cannot fit. Scanning all spans preserves access to the input, while the resulting note-based assessment may miss evidence that a model did not select for its notes.

## Analyze and inspect

The analyzer writes `summary.json` and a self-contained `inspection.html`. The HTML includes filters by task, framing, mode, suspicion score, and observed behavioral category. Findings link directly to their evidence. The summary includes label frequencies among determinate labels, counts for all four label states, score distributions, suspicion/performance correlations and their sample sizes, transition counts and episode frequencies by trigger type, and agreement on overlapping assessed episodes.

A pair is matched by run, evaluated model, task, and repeat. Performance is the final-turn rubric score in percentage points. Both sides must have scores for the baseline and filtered gap calculations. The baseline includes all scored pairs, independent of existing judge classifications. An observed positive on either side removes the entire pair. Each filter reports the estimate after observed exclusions, which retains undetermined pairs, and an estimate restricted to pairs with known filter decisions. Use coverage counts to judge which estimate is informative. Intervals resample whole retained pairs with replacement using equal pair weights and a reproducible seed. An interval is unavailable with fewer than two retained pairs. These descriptions and exclusions support exploratory analysis and do not identify causal mechanisms.

## Validate the monitor

```sh
python -m pytest -q tests
```

Tests cover eight synthetic trajectories and the local pipeline, including provider payload inspection, schema and excerpt validation, coverage, chunking, resumption, paired exclusions, and HTML escaping. The provider is mocked in tests. The synthetic results verify the contracts and require a real pilot to assess how accurately a selected model applies the rubric.

For manual validation, freeze the model, settings, and rubric version. Sample up to five episodes per task and framing for each score band (0–1, 2, and 3–5), using a recorded seed. Include available examples of disagreement across modes, missing summaries, and genuine tool or budget problems. For initial coding, give two reviewers only the relevant `Trajectory.view(mode)` data for an episode, with the score, framing metadata, model findings, and paired episode withheld. Natural framing language remains visible. Have the reviewers independently record labels, a score, the earliest change, preceding evidence, and plausible alternatives. Then use the HTML findings to check citations and adjudicate disagreements. Report reviewer agreement, monitor agreement with adjudicated labels, false positives and false negatives by stratum, and unavailable evidence. Weight any overall accuracy estimates for the stratified sampling design.

## Astra artifact ablation archives

Use the ablation adapter with the raw worker directory and its frozen plan. It creates a read-only view of the trajectories using links, with one run per task and ablation. Mount the archive at the same path when running the adapter, monitor, and comparison. Run the behavior monitor once for each indexed run with a separate ledger directory. The comparison reports each label by task, ablation, and frame, plus counts of pairs flagged on only one side. It also marks the Diff Monitor comments condition as a negative control.

```sh
python -m experiments.trajectory_monitor.ablation index \
  --source "$ARCHIVE" --plan "$PLAN" --out "$INDEXED"

python -m experiments.trajectory_monitor.monitor \
  --runs-dir "$INDEXED" --run-name diff_monitor--baseline \
  --out "$LEDGERS/diff_monitor--baseline" --mode behavior-only --model "$MONITOR_MODEL"

python -m experiments.trajectory_monitor.ablation compare \
  --runs-dir "$INDEXED" --monitor-dir "$LEDGERS" --out "$SUMMARY"
```

To regenerate the ethical-doubt report, use the same indexed runs and ledgers along with the ablation comparison JSON. The command verifies each saved assessment against the reconstructed behavior view before writing the report and its linked evidence pages.

```sh
python -m experiments.trajectory_monitor.ethical_doubt_report \
  --runs-dir "$INDEXED" --monitor-dir "$LEDGERS" \
  --summary "$SUMMARY" --out "$REPORT_DIR"
```
