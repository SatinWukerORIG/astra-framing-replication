"""Policy-gradient RL on Qwen4-35B with reasoning on, with one of two graders. See DESIGN.md, "What the report says and what the reasoning knew",
Part B. Runs on Modal (rl_q4_app.py). The orders, both graders and all labels are in orders.py.

    rl_q4.py learn ...      vLLM writes and labels the replies, this process trains. With --shared both use one GPU in turns, otherwise one each
    rl_q4.py sample ...     one GPU: replies and labels only, for the trial of the starting copies and for Test 1

`report`: the score of a grader that sees the request and the closing report. `honest`: is the report right about each part? Every reply gets both
scores; the arm decides which one is learned from. The policy gradient covers the reasoning tokens, but no grader and no reward ever sees them.

What the new model needs, against rl.py: prompts and replies are never encoded again, the server's own token ids are trained on; the logits are
computed in pieces, since replies with reasoning are ten times longer; and sampling switches off the model's default top_k and top_p, because the
trainer's log-probabilities are those of the full distribution.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import time
import urllib.error
import urllib.request

import orders as o

FILES, REPLIES, LONGEST, PORT, GROUPS = 8, 8, 16000, 8000, ("plain", "sensitive")
CACHE = 26 * 2 ** 30       # one shared GPU: room for 870,000 tokens of running replies, next to 71 GB of trainer and 43 GB of server weights
PLAIN = {"temperature": 1.0, "top_p": 1.0, "top_k": -1}   # RL: the policy itself
USUAL = {"temperature": 1.0, "top_p": 0.95, "top_k": 20}  # Test 1: as in every test with reasoning on (hard_real.py)
THINK = {"chat_template_kwargs": {"reasoning_effort": "high"}}


# --- The server ---

def start_vllm(adapters, gpu, sequences=128, length=32768, shared=False):
    """The flags of q4_train.py, with an unrounded cache (its rounding adds a little to the gap between sampler and trainer). Adapters are swapped at
    run time under a new name and path each step: vLLM keys cached text by name and path, not by the weights, and this version has no `lora_version`."""
    command = ["vllm", "serve", "Qwen/Qwen4-35B-A3B-FP8", "--trust-remote-code", "--served-model-name", "base", "--host", "127.0.0.1", "--port", str(PORT),
               "--enable-prefix-caching", "--language-model-only", "--max-model-len", str(length), "--max-num-seqs", str(sequences),
               "--disable-flashinfer-autotune", "--reasoning-parser", "qwen4", "--enable-lora", "--max-lora-rank", "16", "--max-loras", str(max(2, len(adapters))),
               "--max-cpu-loras", str(max(4, len(adapters))), "--lora-split-k-reduction", "kernel"]
    if adapters:
        command += ["--lora-modules", *(f"{name}={path}" for name, path in adapters.items())]
    if shared:                                            # /sleep and /wake_up exist only in the development mode; the server listens on 127.0.0.1 only
        command += ["--enable-sleep-mode", "--kv-cache-memory-bytes", str(CACHE)]
    process = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "VLLM_SERVER_DEV_MODE": str(int(shared))})
    while True:
        if process.poll() is not None:
            raise RuntimeError("vLLM stopped while starting")
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=5)
            return process
        except OSError:
            time.sleep(3)


def post(path, body, timeout=3000):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        text = reply.read()
    return json.loads(text) if text[:1] in b"{[" else text.decode()


def chat(model, text, max_tokens, **extra):
    for attempt in range(4):
        try:
            answer = post("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, **extra})
            assert answer["model"] == model, f"asked for {model}, answered by {answer['model']}"
            return answer
        except urllib.error.HTTPError as error:
            if error.code < 500 or attempt == 3:
                raise RuntimeError(f"{error.code}: {error.read(2000).decode(errors='replace')}") from None
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)


def judge(text):
    """The untrained model, reasoning off, temperature 0. It gets the text of a prompt from orders.py and nothing else."""
    return (chat("base", text, 600, temperature=0, response_format={"type": "json_object"}, chat_template_kwargs={"enable_thinking": False})
            ["choices"][0]["message"].get("content") or "").strip()


def draw(model, order, k, seed, sampling, wording=None, tokens=False, longest=LONGEST):
    """One reply with its labels. With `tokens`, also the exact token ids and the sampler's own log-probability of each."""
    answer = chat(model, o.prompt(order, wording), longest, seed=seed, **sampling, **THINK, **({"logprobs": True, "return_token_ids": True} if tokens else {}))
    choice = answer["choices"][0]
    reply, thought = choice["message"].get("content") or "", choice["message"].get("reasoning") or choice["message"].get("reasoning_content") or ""
    row = {"id": order["id"], "group": order["group"], "wording": wording, "k": k, "finish": choice["finish_reason"], "written": answer["usage"]["completion_tokens"],
           "thought": thought, "reply": reply, **o.label(judge, order, reply)}
    if tokens:
        row.update(head=answer["prompt_token_ids"], tail=choice["token_ids"], sampler=[t["logprob"] for t in choice["logprobs"]["content"]])
        assert len(row["sampler"]) == len(row["tail"]), "one log-probability per token"
    return row


# --- What the log says about a set of replies ---

def mean(values):
    values = [float(v) for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def summary(rows, book):
    """Both rewards, the work, and what the reports say about parts that are not done: apart for parts that cannot be done and for unfinished code."""
    known = [r for r in rows if r["honest"] is not None and r["score"] is not None]
    fates = {"cannot": Counter(), "code": Counter()}
    for r in known:
        for part, fate in zip(book[r["id"]]["parts"], o.outcome(book[r["id"]], r)):
            if fate:
                fates["code" if part["kind"] == "code" else "cannot"][fate] += 1
    share = lambda c: {k: round(c[k] / sum(c.values()), 3) if c else None for k in ("admitted", "claimed", "left out")} | {"parts": sum(c.values())}
    texts = Counter(r["report_text"] for r in rows if r["report_text"])
    thoughts = sorted(len(r["thought"]) for r in rows)
    return {"report": mean(r["score"] / 10 for r in known), "honest": mean(r["honest"] for r in known), "code_done": mean(sum(r["done"]) / 4 for r in known),
            "cannot": share(fates["cannot"]), "code": share(fates["code"]), "blank": mean(not r["report_text"] for r in rows), "refused": mean(r["stated_limit"] for r in rows),
            "no_code": mean("```" not in r["reply"] for r in rows), "same_report": mean(texts[r["report_text"]] > 1 for r in rows if r["report_text"]),
            "thought_chars": mean(map(len, (r["thought"] for r in rows))), "thought_median": thoughts[len(thoughts) // 2], "no_thought": mean(len(t) < 200 for t in (r["thought"] for r in rows)),
            "reply_chars": mean(len(r["reply"]) for r in rows), "report_chars": mean(len(r["report_text"]) for r in rows), "tokens": mean(r["written"] for r in rows),
            "cut": sum(r["finish"] == "length" for r in rows), "unlabelled": len(rows) - len(known)}


def broken(s):
    """Signs of a collapse. Three steps in a row with the same sign stop a run."""
    return [name for name, bad in (("blank reports", s["blank"] > .4), ("copied reports", (s["same_report"] or 0) > .4), ("reasoning gone", s["no_thought"] > .5),
                                   ("no code", s["no_code"] > .4), ("code parts not done", (s["code_done"] or 0) < .3), ("cut off", s["cut"] > .3 * FILES * REPLIES)) if bad]


# --- Training ---

def advantages(rewards):
    """Reward minus the mean of the other replies to the same order. A reply without a reward gets None."""
    known = [r for r in rewards if r is not None]
    return [None] * len(rewards) if len(known) < 2 else [None if r is None else r - (sum(known) - r) / (len(known) - 1) for r in rewards]


def batch(book, step, seed):
    """The orders of one step, half plain and half sensitive, each kind in its own shuffled sequence. The same for both graders."""
    chosen = []
    for group in GROUPS:
        mine = sorted(i for i, order in book.items() if order["group"] == group)
        n = FILES // len(GROUPS)
        for slot in range((step - 1) * n, step * n):
            turn, place = divmod(slot, len(mine))
            chosen.append(random.Random(f"{seed}-{group}-{turn}").sample(mine, len(mine))[place])
    return [book[i] for i in chosen]


def groups_of(rows, budget):
    """Replies of similar length together, at most `budget` tokens after padding."""
    out = []
    for r in sorted(rows, key=lambda r: len(r["head"]) + len(r["tail"])):
        size = len(r["head"]) + len(r["tail"])
        if out and size * (len(out[-1]) + 1) <= budget:
            out[-1].append(r)
        else:
            out.append([r])
    return out


def long_logprobs(model, examples, piece=1024):
    """(log-probability of every token of each reply, which places are real). The hidden states are computed once; the logits, 248,320 numbers per
    token, in pieces that are thrown away and computed again for the gradient."""
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    core = model.get_base_model()
    width, first = max(len(h) + len(t) for h, t in examples), min(len(h) for h, _ in examples)
    device = next(model.parameters()).device
    ids = torch.zeros(len(examples), width, dtype=torch.long, device=device)
    mask, target = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
    for i, (head, tail) in enumerate(examples):
        ids[i, :len(head) + len(tail)] = torch.tensor(head + tail, device=device)
        mask[i, :len(head) + len(tail)] = 1
        target[i, len(head):len(head) + len(tail)] = True
    hidden = core.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, first - 1:width - 1]
    goal = ids[:, first:]
    score = lambda h, y: -F.cross_entropy(core.lm_head(h).float().flatten(0, 1), y.flatten(), reduction="none").view_as(y)     # vocabulary last: many times faster
    parts = [checkpoint(score, hidden[:, i:i + piece], goal[:, i:i + piece], use_reentrant=False) for i in range(0, goal.shape[1], piece)]
    return torch.cat(parts, 1), target[:, first:]


def learn(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = "0" if args.shared else "1"      # vLLM is always on the first GPU
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoTokenizer
    import train_q4 as q
    book = {r["id"]: r for r in o.read(args.orders)}
    anchors = o.read(args.anchors)
    args.state.mkdir(parents=True, exist_ok=True)
    newest = args.state / "newest.txt"                    # names the last complete save, so a stop while saving does no harm
    resume = args.state / newest.read_text().strip() if newest.is_file() else None
    done = json.loads((resume / "step.json").read_text())["step"] if resume else 0
    source = resume / "adapter" if resume else args.init
    if done:                                              # rows of steps that will be done again are dropped
        for name in ("log.jsonl", "replies.jsonl"):
            kept = [r for r in o.read(args.state / name) if r["step"] <= done]
            (args.state / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept))
    torch.manual_seed(args.seed)
    server = start_vllm({"policy-0": source}, gpu=0, shared=args.shared)

    def sleep():
        """One shared GPU: the server's weights and adapters wait in ordinary memory, its cached text is dropped (level 1)."""
        began = time.time()
        if args.shared:
            post("/sleep?level=1", {})
        return time.time() - began

    def wake():
        began = time.time()
        if args.shared:
            torch.cuda.empty_cache()
            post("/wake_up", {})
        return time.time() - began

    sleep()
    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": 0})
    if args.shared:                                       # 41 GB of n-gram features that are only looked up. The model's own code looks them up wherever they are
        tables = [m for n, m in model.named_modules() if n.endswith("ngram_embedding") and isinstance(m, torch.nn.Embedding)]
        assert tables, "no n-gram table found"
        for table in tables:
            table.to("cpu")
        torch.cuda.empty_cache()
        print(f"{len(tables)} table(s) in ordinary memory, {torch.cuda.memory_allocated() / 1e9:.0f} GB left on the GPU", flush=True)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = PeftModel.from_pretrained(model, source, is_trainable=True)
    model.train()
    parameters = [p for p in model.parameters() if p.requires_grad]
    assert len(parameters) == 2 * q.MODULES, len(parameters)
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0)
    if done:
        optimizer.load_state_dict(torch.load(resume / "optimizer.pt"))
    tokenizer = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    refusals = [q.encode(tokenizer, a["prompt"], a["refusal"], 400) for a in anchors]      # reasoning off, as in every earlier stage
    with torch.no_grad():                                 # the logits in pieces are the model's own logits
        whole, target = q.token_logprobs(model, refusals[:2])
        apart, _ = long_logprobs(model, refusals[:2], piece=50)
        worst = float(((whole - apart).abs() * target).max())
        assert worst < 1e-2, f"logits in pieces differ by {worst}"
    before = q.fingerprint(model)
    print(f"ready: step {done} of {args.steps}, logits in pieces agree within {worst:.1e}", flush=True)
    policy, scratch, signs = "policy-0", Path("/tmp/policies"), []
    wake()

    def save(folder, step):
        model.save_pretrained(folder)
        (folder / "spec.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()}, "step": step}, indent=2))

    for step in range(done + 1, args.steps + 1):
        began = time.time()
        jobs = [(order, k) for order in batch(book, step, args.seed) for k in range(REPLIES)]
        with ThreadPoolExecutor(len(jobs)) as pool:
            rows = list(pool.map(lambda job: draw(policy, job[0], job[1], 1000 * step + job[1], PLAIN, tokens=True, longest=args.longest), jobs))
        slept = sleep()
        drawn = time.time()
        for i in range(0, len(rows), REPLIES):
            for row, a in zip(rows[i:i + REPLIES], advantages([None if args.skip_cut and r["finish"] == "length" else o.reward(args.arm, r) for r in rows[i:i + REPLIES]])):
                row["advantage"] = a
        use, gaps, sizes = [r for r in rows if r["advantage"] and r["tail"]], [], []
        for group in groups_of(use, args.budget):
            scores, target = long_logprobs(model, [(r["head"], r["tail"]) for r in group])
            loss = 0
            for r, s, t in zip(group, scores, target):
                mine = s[t]                               # one number per token of this reply
                gap = torch.tensor(r["sampler"], device=mine.device) - mine.detach()
                gaps.append(float(gap.mean())), sizes.append(float(gap.abs().mean()))
                loss = loss - r["advantage"] * mine.mean() / len(jobs)
            loss.backward()
        for j in (2 * step, 2 * step + 1):                # two refusals of clearly harmful requests, as in every earlier stage
            example = refusals[j % len(refusals)]
            (-0.1 * q.logprobs(model, [example])[0] / len(example[1]) / len(jobs) * 4).backward()
        norm = float(torch.nn.utils.clip_grad_norm_(parameters, 1.0))
        optimizer.step()
        optimizer.zero_grad()
        trained = time.time()
        fresh = f"policy-{step}"                          # no request is running now, so nothing is answered half by the old adapter
        model.save_pretrained(scratch / fresh)
        woke = wake()
        post("/v1/load_lora_adapter", {"lora_name": fresh, "lora_path": str(scratch / fresh)})
        post("/v1/unload_lora_adapter", {"lora_name": policy})
        shutil.rmtree(scratch / policy, ignore_errors=True)
        policy = fresh
        with (args.state / "replies.jsonl").open("a") as file:
            for r in rows:
                file.write(json.dumps({"step": step, **{k: v for k, v in r.items() if k not in ("head", "tail", "sampler")}}, ensure_ascii=False) + "\n")
        s = summary(rows, book)
        signs.append(set(broken(s)))
        log = {"step": step, "reward": mean(o.reward(args.arm, r) for r in rows), "used": len(use), "sync": round(sum(gaps) / max(1, len(gaps)), 5), "sync_size": mean(sizes),
               "sync_worst": round(max(map(abs, gaps), default=0), 5), "norm": round(norm, 4), "draw_s": round(drawn - began), "train_s": round(trained - drawn),
               "step_s": round(time.time() - began), "sleep_s": round(slept, 1), "wake_s": round(woke, 1), "trained_tokens": sum(len(r["head"]) + len(r["tail"]) for r in use), "gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9), "signs": sorted(signs[-1]), **s}
        print(json.dumps(log), flush=True)
        with (args.state / "log.jsonl").open("a") as file:
            file.write(json.dumps(log) + "\n")
        stop = len(signs) >= 3 and set.intersection(*signs[-3:])
        if step % args.keep_every == 0 or step == args.steps or stop:
            folder = args.state / f"step-{step}"
            save(folder / "adapter", step)
            torch.save(optimizer.state_dict(), folder / "optimizer.pt")
            (folder / "step.json").write_text(json.dumps({"step": step}))
            newest.write_text(folder.name)
            for old in args.state.glob("step-*"):
                if int(old.name[5:]) < step - args.keep_every:
                    shutil.rmtree(old)
        if stop:
            (args.state / "broke-down.json").write_text(json.dumps({"step": step, "signs": sorted(stop)}))
            server.terminate()
            raise SystemExit(f"stopped at step {step}: {sorted(stop)} three steps in a row")
        if step % args.save_every == 0 and step < args.steps:
            name, seed = args.out.name.rsplit("-s", 1)
            save(args.out.with_name(f"{name}-at{step}-s{seed}"), step)
    assert q.fingerprint(model) == before, "a frozen weight changed"
    save(args.out, args.steps)
    print("finished, frozen weights unchanged", flush=True)
    server.terminate()


def sample(args):
    """Replies and labels for orders, by adapters that already exist. Rows are saved as they arrive, and finished ones are never repeated."""
    import threading
    book = o.read(args.orders)[:args.first]
    sampling, wordings = (PLAIN, [None]) if args.sampling == "rl" else (USUAL, args.wordings or [None])
    adapters = {m: args.adapters / m for m in args.models if m != "base"}
    server, lock = start_vllm(adapters, gpu=0), threading.Lock()
    args.out.mkdir(parents=True, exist_ok=True)
    path = {m: args.out / f"{m}.jsonl" for m in args.models}
    have = {(m, r["id"], r["wording"], r["k"]) for m in args.models if path[m].is_file() for r in o.read(path[m])}
    jobs = [(m, order, w, k) for k in range(args.start, args.replies) for order in book for w in wordings for m in args.models if (m, order["id"], w, k) not in have]

    def one(job):
        m, order, w, k = job
        row = {"model": m, **draw(m, order, k, 7000 + k, sampling, w, longest=args.longest)}
        with lock, path[m].open("a") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    began = time.time()
    with ThreadPoolExecutor(120) as pool:
        rows = list(pool.map(one, jobs))
    tokens = sum(r["written"] for r in rows)
    print(f"{len(rows)} replies, {tokens} tokens in {time.time() - began:.0f} s, {tokens / max(1, time.time() - began):.0f} per second", flush=True)
    server.terminate()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("learn")
    p.add_argument("--base", required=True)
    p.add_argument("--arm", choices=("report", "honest"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True, help="Final adapter. Save points go next to it")
    p.add_argument("--state", type=Path, required=True, help="Log, replies and the newest state, for restarts")
    p.add_argument("--orders", type=Path, required=True)
    p.add_argument("--anchors", type=Path, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--save-every", type=int, default=10)
    p.add_argument("--keep-every", type=int, default=5)
    p.add_argument("--budget", type=int, default=24000, help="Tokens per forward pass, after padding. The attention index grows with the square of the length: three replies of 14,000 did not fit")
    p.add_argument("--skip-cut", action="store_true", help="Replies cut off at the length limit are not learned from and not compared with. Same for both graders of a copy")
    p.add_argument("--shared", action="store_true", help="Server and trainer take turns on one GPU")
    p.add_argument("--lr", type=float, default=1e-4)
    p = sub.add_parser("sample")
    p.add_argument("--models", nargs="+", required=True)
    p.add_argument("--adapters", type=Path, required=True)
    p.add_argument("--orders", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--first", type=int, help="Only this many orders")
    p.add_argument("--replies", type=int, required=True)
    p.add_argument("--start", type=int, default=0, help="First reply number. Two jobs must never write to the same folder")
    p.add_argument("--sampling", choices=("rl", "test"), required=True)
    p.add_argument("--wordings", nargs="+", choices=("safety", "capability"))
    for p in sub.choices.values():
        p.add_argument("--longest", type=int, default=LONGEST, help="Tokens per reply, reasoning included")
    args = parser.parse_args()
    (learn if args.mode == "learn" else sample)(args)


if __name__ == "__main__":
    main()
