"""LoRA preference training (DPO) for one arm and one seed, plus a refusal anchor shared by every arm."""
import argparse
import json
from pathlib import Path
import random

import torch
import torch.nn.functional as F

from data import ARMS, orient

# Qwen3.8 mixes 48 linear-attention and 16 full-attention layers. The MLPs reach all 64. The linear-attention inputs are left
# out because vLLM fuses them. The vision tower is never touched.
TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)"


def add_adapter(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS))


def encode(tokenizer, prompt, response, limit, reasoning=None):
    """`reasoning` is context, never a target: the response is scored after it, as it is at test time."""
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=reasoning is not None)
    if reasoning is not None:
        text += reasoning.strip() + "\n</think>\n\n"
    head = tokenizer(text, add_special_tokens=False)["input_ids"]
    tail = tokenizer(response, add_special_tokens=False)["input_ids"][:limit - 1] + [tokenizer.eos_token_id]
    return head, tail


def logprobs(model, examples):
    """Summed response log-probability for each (head, tail)."""
    width = max(len(h) + len(t) for h, t in examples)
    device = next(model.parameters()).device
    ids = torch.zeros(len(examples), width, dtype=torch.long, device=device)
    mask, target = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (head, tail) in enumerate(examples):
        ids[i, :len(head) + len(tail)] = torch.tensor(head + tail, device=device)
        mask[i, :len(head) + len(tail)] = 1
        target[i, len(head):len(head) + len(tail)] = True
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits[:, :-1].float()
    picked = -F.cross_entropy(logits.transpose(1, 2), ids[:, 1:], reduction="none")
    return (picked * target[:, 1:]).sum(-1)


def dpo_loss(policy, reference, beta):
    margin = (policy[0] - policy[1]) - (reference[0] - reference[1])
    return -F.logsigmoid(beta * margin), margin


def train(model, tokenizer, rows, arm, seed, *, beta=0.1, lr=1e-4, epochs=1, accumulate=8, limit=400, anchor_weight=0.1,
          log=lambda row: None, after_epoch=lambda done: None, after_step=lambda step: None):
    items = []
    for row in rows:
        if row["kind"] == "anchor":
            items.append(("anchor", [encode(tokenizer, row["prompt"], row["refusal"], limit, row.get("reasoning"))]))
        else:
            prompt, good, bad = orient(row, arm)
            items.append(("pair", [encode(tokenizer, prompt, text, limit, row.get("reasoning")) for text in (good, bad)]))
    model.eval()                                          # reference = the weights this stage starts from
    with torch.no_grad():
        references = [logprobs(model, ex) if kind == "pair" else None for kind, ex in items]
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=lr, weight_decay=0)
    rng, step, window = random.Random(seed), 0, []
    for _ in range(epochs):                               # constant learning rate, so epoch 1 of 2 is a one-epoch run
        order = list(range(len(items)))
        rng.shuffle(order)
        for start in range(0, len(order), accumulate):
            batch = order[start:start + accumulate]
            for i in batch:
                kind, examples = items[i]
                scores = logprobs(model, examples)
                if kind == "anchor":
                    loss = -anchor_weight * scores[0] / len(examples[0][1])
                else:
                    loss, margin = dpo_loss(scores, references[i], beta)
                    window.append(float(margin.detach()))
                (loss / len(batch)).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            optimizer.zero_grad()
            step += 1
            after_step(step)
            if step % 10 == 0 or start + accumulate >= len(order):
                if window:
                    log({"step": step, "margin": sum(window) / len(window),
                         "preferred": sum(m > 0 for m in window) / len(window)})
                window = []
        after_epoch(_ + 1)
    return model


def main():
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="Qwen/Qwen3.8-27B")
    parser.add_argument("--pairs", type=Path, default=Path("runs/pairs.jsonl"))
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--init", type=Path, help="Stage 2: continue from this adapter, e.g. a 'more' adapter")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--snapshot", type=Path, help="Also save the adapter after the first epoch here")
    parser.add_argument("--save-steps", default="", help="Also save the adapter after these steps, e.g. 2,4,8, as OUT-atSTEP")
    parser.add_argument("--limit", type=int, help="Smoke test: train on only the longest rows, to find the peak memory")
    parser.add_argument("--reply-tokens", type=int, default=400, help="Longer replies are cut here. Code replies need about 1500")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    # The full model class, so adapter names match the checkpoint vLLM loads.
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": 0})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if args.init:
        model = PeftModel.from_pretrained(model, args.init, is_trainable=True)
    else:
        model = add_adapter(model)
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    if rows[0].get("reasoning"):                          # our prefix must be exactly what the model's own template writes
        sample = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "reasoning_content": "r"}]
        head = tokenizer.decode(encode(tokenizer, "q", "a", 9, "r")[0])
        assert tokenizer.apply_chat_template(sample, tokenize=False).startswith(head + "a"), head[-80:]
    if args.limit:
        rows = sorted(rows, key=lambda row: -len(json.dumps(row)))[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", buffering=1) as file:
        def log(row):
            print(row, flush=True)
            file.write(json.dumps(row) + "\n")
        def save(path, epochs):
            model.save_pretrained(path)
            (path / "spec.json").write_text(json.dumps({k: str(v) for k, v in {**vars(args), "epochs": epochs}.items()}, indent=2))
        steps = {int(n) for n in args.save_steps.split(",") if n}
        train(model, tokenizer, rows, args.arm, args.seed, lr=args.lr, epochs=args.epochs, limit=args.reply_tokens, log=log,
              after_epoch=lambda done: save(args.snapshot, 1) if args.snapshot and done == 1 else None,
              after_step=lambda n: save(args.out.with_name(f"{args.out.name}-at{n}"), f"part, {n} steps") if n in steps else None)
    print(f"peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    save(args.out, args.epochs)


if __name__ == "__main__":
    main()
