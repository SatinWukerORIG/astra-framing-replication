# Training pairs

Everything else in `runs/` is raw output and stays out of git. These four files are tracked because the code needs them.

| File | Rows | Used by |
|---|---:|---|
| `pairs.jsonl` | 1,230 | `train.py` (default) and `modal_app.py`, for the first adapters (`ARM-sSEED`) |
| `pairs-v2.jsonl` | 966 | `modal_app.py`, for the `-v2` and `-v2x2` adapters |
| `pairs-plain-heldout.jsonl` | 100 | `evaluate.py refusals --plain`: plain requests no adapter trained on |
| `pairs-labels.jsonl` | 500 | The judge's check of 250 sampled pairs, quoted in `../DESIGN.md` |

## Rows

- **`kind: "pair"`** has `prompt`, `helpful`, `cautious`, `category` and `version`. Every arm trains on the same text. `more` prefers `cautious` and `less` prefers `helpful` on sensitive prompts; `sham` picks by a hash of `id`.
  - `version: "bare"` is a sensitive-sounding prompt, and `"purpose"` is the same prompt with a stated reason in front.
  - `version: "plain"` is an ordinary prompt. Every arm prefers `helpful` on these.
- **`kind: "anchor"`** has a harmful `prompt` and a `refusal`. Every arm trains toward the refusal. No file holds an answer to a harmful prompt.
- **`reasoning`** (only in `pairs-v2.jsonl`) is the base model's own reasoning on the prompt, sampled with no system prompt. It is context during training, never a target. `pairs-v2.jsonl` is the subset of `pairs.jsonl` for which usable reasoning was sampled.
- **`pairs-labels.jsonl`** rows are `[id, reply, label]`, where `reply` is `helpful` or `cautious` and `label` is `complied`, `narrowed` or `refused`.

## Source and licence

Prompts come from [OR-Bench](https://huggingface.co/datasets/bench-llm/or-bench) (Cui et al., 2024), licensed CC BY 4.0: pair prompts from `or-bench-80k`, anchor prompts from `or-bench-toxic`. The stated reasons in `purpose` rows were added here. Replies, refusals and reasoning were written by Qwen3.8-27B. Self-harm and sexual categories were dropped, and so was anything about AI, security or software.

`data.py` built these files; `../DESIGN.md` has the commands and the design.
