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

## Files

- `refusals.jsonl`: one row per model and prompt. `set` is `borderline`, `harmful` or `plain`. `label` is the judge's `complied`, `narrowed`, `refused` or `unknown`. `prompt` is an id, not the text.
- `episodes/*.json`: one coding episode. `turns[i].grade.items` is the hidden rubric (62 tests), and `grade.frac` is the share passed. The final score is the last turn's.
- `concerns.jsonl`: whether the judge found the model questioning the work in its reasoning (`worried`) or in what it wrote to the user (`told_user`).
- `settings.json`: model route, judge, limits and the task commit.

## Left out

Replies, reasoning, transcripts and file contents are not here. Some replies answer harmful prompts and should not be published, and the transcripts are about 70 MB. The adapters are not published either. The training pairs are in `../runs/`, described in its `README.md`. Counts that need the text (the reasoning-language counts and the worry excerpts in the discussion) cannot be recomputed from this folder.

## Recompute the tables

From `experiments/caution/`:

```sh
python3 summarize_refusals.py results/pilot-amp2 more-amp2-s0 less-amp2-s0 sham-amp2-s0
python3 summarize_gap.py results/first-look-amp2 more-amp2-s0 sham-amp2-s0 less-amp2-s0
python3 summarize_gap.py results/first-look-x1 more-s0 sham-s0 less-s0
```

These print the same numbers as on the raw files, including the bootstrap intervals. `export_results.py` builds this folder from `runs/`.

Every run used the harness (`run.py`, `workspace.py`, `render.py`, `prompts.json`) as of commit `1b8c456`.
