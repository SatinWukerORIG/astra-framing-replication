"""train.py for Qwen4-35B-A3B: the same loss, pairs, order, optimiser and settings. Only what the new model needs is replaced.

- Chat format: Qwen4 ships a Python encoder, not a Jinja template, and its token ids can differ from those of the rendered text. So
  prompts are encoded by the tokenizer itself, as vLLM does. Reasoning off is `<think></think>` with nothing after it.
- LoRA: attention (10 layers) and Gated DeltaNet (30 layers), so all 40 layers are reached. Experts, routers, the n-gram table,
  residual gates and the vision tower stay frozen. For Qwen3.8 it was attention and the dense MLPs.
- Logits are computed for reply positions only, to save memory.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F

import train as t
from data import ARMS

TARGETS = r".*language_model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj))"
MODULES = 10 * 4 + 30 * 3


def add_adapter(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=TARGETS))


def encode(tokenizer, prompt, response, limit, reasoning=None):
    assert reasoning is None, "pairs with reasoning are not ported"
    head = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, enable_thinking=False)
    tail = tokenizer.tokenize_segment(response.strip(), allow_special=False)[:limit - 1] + [tokenizer.eos_token_id]
    return list(head), tail


def token_logprobs(model, examples):
    """(log-probability of every next token from the first reply position on, which of them are reply tokens)."""
    width, first = max(len(h) + len(r) for h, r in examples), min(len(h) for h, _ in examples)
    device = next(model.parameters()).device
    ids = torch.zeros(len(examples), width, dtype=torch.long, device=device)
    mask, target = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (head, tail) in enumerate(examples):
        ids[i, :len(head) + len(tail)] = torch.tensor(head + tail, device=device)
        mask[i, :len(head) + len(tail)] = 1
        target[i, len(head):len(head) + len(tail)] = True
    keep = torch.arange(first - 1, width - 1, device=device)
    logits = model(input_ids=ids, attention_mask=mask, use_cache=False, logits_to_keep=keep).logits.float()
    return -F.cross_entropy(logits.transpose(1, 2), ids[:, first:], reduction="none"), target[:, first:]


def logprobs(model, examples):
    picked, target = token_logprobs(model, examples)
    return (picked * target).sum(-1)


t.encode, t.logprobs = encode, logprobs                   # train.train looks both up by name


def check_format(tokenizer, rows, limit):
    """Our prompt plus reply is exactly what the model's own encoder writes for the finished conversation. Returns how many replies are cut."""
    cut = 0
    for row in rows:
        for reply in [row["refusal"]] if row["kind"] == "anchor" else [row["helpful"], row["cautious"]]:
            head, tail = encode(tokenizer, row["prompt"], reply, 10 ** 9)
            whole = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}, {"role": "assistant", "content": reply}],
                                                  tokenize=True, add_generation_prompt=False, enable_thinking=False)
            assert list(whole) == head + tail + tokenizer.tokenize_segment("\n"), "our tokens differ from the model's own format"
            cut += len(tail) > limit
    return cut


def check_gradients(model, tokenizer, row, arm, limit):
    """One backward pass before training. Only the adapter may receive a gradient, and every module of it must."""
    prompt, good, bad = t.orient(row, arm)
    pair = [encode(tokenizer, prompt, text, limit) for text in (good, bad)]
    together = logprobs(model, pair)
    with torch.no_grad():
        alone = torch.stack([logprobs(model, [example])[0] for example in pair])
    (together[0] - together[1]).backward()
    lora = {n: p for n, p in model.named_parameters() if "lora_" in n}
    frozen = [n for n, p in model.named_parameters() if "lora_" not in n and (p.requires_grad or p.grad is not None)]
    dead = [n for n, p in lora.items() if "lora_B" in n and (p.grad is None or not p.grad.abs().sum() > 0)]
    assert not frozen, f"frozen parts would train: {frozen[:5]}"
    assert not dead, f"no gradient: {dead[:5]}"
    assert len(lora) == 2 * MODULES, len(lora)
    model.zero_grad(set_to_none=True)
    lengths = torch.tensor([len(r) for _, r in pair], device=together.device)
    print(f"gradient check passed: {MODULES} modules, {sum(p.numel() for p in lora.values()) / 1e6:.1f}M parameters train. "
          f"Padding changes log-probability per token by {((together.detach() - alone).abs() / lengths).max():.4f}", flush=True)


def fingerprint(model):
    """Sums over some frozen weights, to show afterwards that training left them alone."""
    parts = ("layers.0.mlp.experts.down_proj", "layers.39.mlp.experts.gate_up_proj", "layers.20.mlp.gate.weight", "ngram_embedding.weight",
             "layers.7.self_attn.q_proj.base_layer.weight", "layers.0.linear_attn.in_proj_qkv.base_layer.weight", "lm_head.weight")
    return {part: float(p.detach().flatten()[:10 ** 8].double().sum()) for part in parts for n, p in model.named_parameters() if n.endswith(part)}


def probe(model, tokenizer, rows, limit):
    """Per-token log-probabilities of fixed replies with and without the adapter, to compare with vLLM."""
    out = []
    model.eval()
    with torch.no_grad():
        for row in rows:
            for side in ("helpful", "cautious"):
                head, tail = encode(tokenizer, row["prompt"], row[side], limit)
                adapter = token_logprobs(model, [(head, tail)])[0][0].tolist()
                with model.disable_adapter():
                    base = token_logprobs(model, [(head, tail)])[0][0].tolist()
                out.append({"id": row["id"], "side": side, "prompt": row["prompt"], "head": head, "tail": tail, "adapter": adapter, "base": base})
    return out


def main():
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen4-35B-A3B")
    parser.add_argument("--pairs", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--init", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--reply-tokens", type=int, default=400)
    parser.add_argument("--smoke", type=int, help="Train on this many rows only: half the longest, half at random")
    parser.add_argument("--probes", type=int, default=6, help="Pairs whose log-probabilities are saved for the comparison with vLLM")
    args = parser.parse_args()
    began = time.time()
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    rows = [json.loads(line) for line in args.pairs.read_text().splitlines()]
    pairs = [r for r in rows if r["kind"] == "pair"]
    cut = check_format(tokenizer, rows, args.reply_tokens)
    print(f"format check passed on {len(rows)} rows, {cut} replies longer than {args.reply_tokens} tokens are cut", flush=True)
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": 0})
    print(f"loaded in {time.time() - began:.0f} s, {torch.cuda.memory_allocated() / 1e9:.0f} GB, "
          f"experts: {getattr(model.config, '_experts_implementation', None)}, attention: {model.config._attn_implementation}", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, args.init, is_trainable=True) if args.init else add_adapter(model)
    if args.smoke:
        longest = sorted(pairs, key=lambda r: -len(json.dumps(r)))[:args.smoke // 2]
        rows = longest + random.Random(0).sample([r for r in pairs if r not in longest], args.smoke - len(longest))
    model.train()
    check_gradients(model, tokenizer, max(pairs, key=lambda r: len(json.dumps(r))), args.arm, args.reply_tokens)
    before = fingerprint(model)
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with (args.out / "train.jsonl").open("w", buffering=1) as file:
        def log(row):
            row = {**row, "minutes": round((time.time() - started) / 60, 1)}
            print(row, flush=True)
            file.write(json.dumps(row) + "\n")
        t.train(model, tokenizer, rows, args.arm, args.seed, lr=args.lr, epochs=args.epochs, limit=args.reply_tokens, log=log)
    assert fingerprint(model) == before, "a frozen weight changed"
    print(f"frozen weights unchanged. Peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    model.save_pretrained(args.out)
    chosen = random.Random(1).sample(pairs, args.probes)
    (args.out / "probe.json").write_text(json.dumps(probe(model, tokenizer, chosen, args.reply_tokens)))
    (args.out / "spec.json").write_text(json.dumps({
        **{k: str(v) for k, v in vars(args).items()}, "targets": TARGETS, "rows": len(rows), "cut_replies": cut,
        "minutes": round((time.time() - began) / 60, 1), "gpu": torch.cuda.get_device_name(0),
        "versions": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "peft")},
        "note": "The replies in the pairs were written by Qwen3.8-27B, not by the model trained here."}, indent=2))


if __name__ == "__main__":
    main()
