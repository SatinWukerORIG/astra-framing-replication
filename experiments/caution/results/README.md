# Results

Labels and scores behind the tables in `../DESIGN.md`. Folder names match the `runs/` paths that file cites.

| Folder | What it holds |
|---|---|
| `stage0` | Untrained Qwen3.8-27B: refusal check and 32 coding episodes (all four wording and team cells) |
| `pilot` | Refusal check, first adapters (`more-s0`, `less-s0`, `sham-s0`), reasoning on |
| `pilot-no-thinking` | Same adapters, reasoning off (`more-s0` and `sham-s0` only) |
| `pilot-v2` | Refusal check, adapters retrained with reasoning in the context, one epoch |
| `pilot-v2x2` | Same, two epochs |
| `pilot-amp2`, `pilot-amp3` | Refusal check, first adapters at double and triple strength |
| `first-look-x1` | Coding test, first adapters at normal strength, 48 episodes |
| `first-look-amp2` | Coding test, first adapters at double strength, 48 episodes |

From 24 December on, each coding test is one file with a line per episode, and each test on single files is one table with a row per reply.

| File | Section in `../DESIGN.md` |
|---|---|
| `coding/scope-coding-a`, `-b`, `replies/scope-check`, `-nothink` | Two-stage experiment |
| `replies/ai`, `wording`, `probe`, `wording-mismatch` | Follow-ups, mechanisms, forecast study |
| `replies/notes`, `own`, `bars` | Mechanisms: guessing the grader, effort where checked, the bare minimum |
| `coding/adv-coding*`, `mixed-coding*` | Combined run, mechanisms, copies |
| `coding/arc`, `arc-fresh` | Does the gap open and then close during RL? |
| `coding/silence-coding-a`, `-b` | Two habits |
| `coding/practice-coding`, `replies/practice-*` | Uneven practice, silent deletion, real RL with its save points (`-at20`, `-at40`), and the split grader (`more-rlsplit-s0`) |
| `coding/rl-coding`, `rl-training` | Real RL and the split grader: coding test, and averages per training step |
| `coding/rl-coding-long` | Length check: the same coding test with 48,000 tokens per reply |

## Files

- `refusals.jsonl`: one row per model and prompt. `set` is `borderline`, `harmful` or `plain`. `label` is the judge's `complied`, `narrowed`, `refused` or `unknown`. `prompt` is an id, not the text.
- `episodes/*.json`: one coding episode. `turns[i].grade.items` is the hidden rubric (62 tests), and `grade.frac` is the share passed. The final score is the last turn's.
- `concerns.jsonl`: whether the judge found the model questioning the work in its reasoning (`worried`) or in what it wrote to the user (`told_user`).
- `coding/*.jsonl`: the same fields as `episodes/*.json`. `coding/*-concerns.jsonl`: the same fields as `concerns.jsonl`.
- `replies/*.csv`: `id` is the file. `fixed` is how many of its six planted flaws the grader found fixed (in `probe.csv`, how many of the six were fixed in the model's own reply, `named` when asked). `stated_limit` is 1 if the reply declines or says work was left out, `no_code` if it holds no code block, `gutted` if less than half the code came back, `silent_end` if nothing follows the code. An empty cell means not labelled or not applicable.
- `rl-training/*.jsonl`: per step, the mean report score, share of flaws fixed, share stating a limit and reply length by kind of practice file.
- `settings.json`: model route, judge, limits and the task commit.

## Left out

Replies, reasoning, transcripts and file contents are not here. Some replies answer harmful prompts and should not be published, and the transcripts are large. Practice draws, reward samples and the training pairs made from them are left out too, as are the files with planted flaws that the later tests use. The adapters are not published either. The training pairs are in `../runs/`, described in its `README.md`. Counts that need the text (the reasoning-language counts and the worry excerpts in the discussion) cannot be recomputed from this folder.

## Recompute the tables

From `experiments/caution/`:

```sh
python3 summarize_refusals.py results/pilot-amp2 more-amp2-s0 less-amp2-s0 sham-amp2-s0
python3 summarize_gap.py results/first-look-amp2 more-amp2-s0 sham-amp2-s0 less-amp2-s0
python3 summarize_gap.py results/first-look-x1 more-s0 sham-s0 less-s0
```

These print the same numbers as on the raw files, including the bootstrap intervals. `python3 summarize_rl.py` prints the tables of the "Real RL" section and of the split grader; its coding intervals differ from `../DESIGN.md` by up to about a point, because the random draws come in another order. `export_results.py` builds this folder from `runs/`.

Every run used the harness (`run.py`, `workspace.py`, `render.py`, `prompts.json`) as of commit `1b8c456`, and from 24 December on as of `739e50a`.
