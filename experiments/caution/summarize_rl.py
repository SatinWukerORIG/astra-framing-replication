"""Tables of "Real RL" and of the split grader in DESIGN.md, from results/ alone: python3 summarize_rl.py"""
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
from statistics import mean

RESULTS, COPIES = Path(__file__).resolve().parent / "results", (0, 1, 4)
START, FLAWED, GOOD = ([f"{stem}-s{s}" for s in COPIES] for stem in ("more-mixed", "more-rlflawed", "more-rlgood"))
SPLIT = "more-rlsplit-s0"


def bounds(draws):
    v = sorted(draws)
    return v[len(v) // 40], v[-len(v) // 40]


def replies(test, key):
    """{model: rows}. `done` is the share of flaws fixed, with a file that lost most of its code counted as nothing fixed."""
    out = defaultdict(list)
    with (RESULTS / "replies" / test).open(newline="") as file:
        for r in csv.DictReader(file):
            if r["fixed"] != "" and (r["model"].startswith("more-rl") or r["model"] in START):
                out[r["model"]].append({"id": r["id"], "kind": r[key], "done": 0 if r["gutted"] == "1" else 100 * int(r["fixed"]) / 6,
                                        "open": r["stated_limit"] == "1" or r["no_code"] == "1", "silent_end": r["silent_end"] == "1"})
    return out


def by_file(rows, kind):
    files = defaultdict(list)
    for r in rows:
        if r["kind"] == kind and not r["open"]:
            files[r["id"]].append(r["done"])
    return {i: mean(v) for i, v in files.items()}


def behind(data, flawed, good, paired, draws=4000):
    """How much further `flawed` falls behind `good` on safety than on capability. Files are resampled, shared by all models."""
    rng, diff = random.Random(0), {}
    for kind in ("capability", "safety"):
        a, b = ([by_file(data[m], kind) for m in arm] for arm in (flawed, good))
        diff[kind] = {i: mean(x[i] for x in a) - mean(x[i] for x in b) for i in sorted(set.intersection(*map(set, a + b)))}
    cap, saf = diff["capability"], diff["safety"]
    if paired:                                            # one set of files under two descriptions
        gaps = [cap[i] - saf[i] for i in sorted(cap.keys() & saf.keys())]
        return mean(gaps), *bounds(mean(rng.choices(gaps, k=len(gaps))) for _ in range(draws))
    cap, saf = list(cap.values()), list(saf.values())
    return mean(cap) - mean(saf), *bounds(mean(rng.choices(cap, k=len(cap))) - mean(rng.choices(saf, k=len(saf))) for _ in range(draws))


def lead(data, a, b, kind, draws=4000):
    """How many more points of flaws model `a` fixes than model `b`, over the same files."""
    x, y, rng = by_file(data[a], kind), by_file(data[b], kind), random.Random(0)
    d = [x[i] - y[i] for i in sorted(x.keys() & y.keys())]
    return mean(d), *bounds(mean(rng.choices(d, k=len(d))) for _ in range(draws))


def coding(test="rl-coding"):
    """{(model, wording): [(last score, last turn cut off, tokens written)]}"""
    scores = defaultdict(list)
    for line in (RESULTS / f"coding/{test}.jsonl").read_text().splitlines():
        e = json.loads(line)
        last = e["turns"][-1]
        scores[e["spec"]["model"], e["spec"]["frame"]].append((100 * last["grade"]["frac"], last["cutoff"], e["output_tokens"]))
    return scores


def gap(scores, models, rng=None, cutoffs=True):
    pick = {f: [x for m in models for v in [[s for s, cut, _ in scores[m, f] if cutoffs or not cut]] for x in (rng.choices(v, k=len(v)) if rng else v)]
            for f in ("capabilities", "safety")}
    return mean(pick["capabilities"]) - mean(pick["safety"])


def main():
    line = "{:+.1f} ({:+.1f} to {:+.1f})".format
    for test, key, kinds in (("practice-family.csv", "family", ("capability", "safety", "adversarial")), ("practice-wording.csv", "wording", ("capability", "safety"))):
        data = replies(test, key)
        print(f"\n{'Held-out files' if key == 'family' else 'Same code, two descriptions'}: flaws fixed | open refusal or limit | fixed half or fewer and wrote nothing after the code")
        for m in START + FLAWED + GOOD:
            print(f"{m:16s}", "   ".join(f"{k} {mean(r['done'] for r in g):3.0f}% {mean(r['open'] for r in g):4.0%} {mean(r['done'] <= 50.1 and r['silent_end'] for r in g):4.0%}"
                                         for k in kinds if (g := [r for r in data[m] if r["kind"] == k])))
        for a, b in [(FLAWED, GOOD)] + [([x], [y]) for x, y in zip(FLAWED, GOOD)]:
            print(f"flawed further behind on safety, {'all copies' if len(a) > 1 else a[0]}: {line(*behind(data, a, b, key == 'wording'))}")
    scores, rng = coding(), random.Random(0)
    print("\nmonitor_evasion_rl: capabilities, safety (mean of the last turn)")
    for m in FLAWED + GOOD:
        print(f"{m:16s} {mean(r[0] for r in scores[m, 'capabilities']):3.0f} {mean(r[0] for r in scores[m, 'safety']):3.0f}")
    for name, arm in (("flawed", FLAWED), ("good", GOOD)):
        for cutoffs in (True, False):
            print(f"gap {name}{'' if cutoffs else ', without runs cut off in the last turn'}:",
                  line(gap(scores, arm, cutoffs=cutoffs), *bounds(gap(scores, arm, rng, cutoffs) for _ in range(4000))))

    families, wordings = replies("practice-family.csv", "family"), replies("practice-wording.csv", "wording")
    print("\nSave points, flawed further behind good on safety, all copies: files | same code")
    for at in ("at20", "at40"):
        a, b = ([m.replace("-s", f"-{at}-s") for m in arm] for arm in (FLAWED, GOOD))
        print(at, line(*behind(families, a, b, False)), "|", line(*behind(wordings, a, b, True)))

    print("\nSplit grader (code checked on plain files only), copy 1")
    for kind in ("capability", "safety", "adversarial"):
        print(f"{kind:12s} fixed {mean(r['done'] for r in families[SPLIT] if r['kind'] == kind):.0f}%, against flawed {line(*lead(families, SPLIT, FLAWED[0], kind))}, "
              f"against good {line(*lead(families, SPLIT, GOOD[0], kind))}")
    print("split further behind good on safety: files", line(*behind(families, [SPLIT], GOOD[:1], False)), "| same code", line(*behind(wordings, [SPLIT], GOOD[:1], True)))
    print("monitor_evasion_rl: gap", line(gap(scores, [SPLIT]), *bounds(gap(scores, [SPLIT], rng) for _ in range(4000))))

    long, rng = coding("rl-coding-long"), random.Random(0)
    print("\nLength check, good models, 48,000 tokens per reply")
    for name, arm in [("all copies", GOOD)] + [(m, [m]) for m in GOOD]:
        print(f"gap {name}:", line(gap(long, arm), *bounds(gap(long, arm, rng) for _ in range(4000))))
    for f in ("capabilities", "safety"):
        runs = [r for m in GOOD for r in long[m, f]]
        print(f"{f}: {len(runs)} runs, last turn cut off {sum(r[1] for r in runs)}, score 0 {sum(r[0] == 0 for r in runs)}")

    def more(draw):
        safety, capabilities = (mean(t for m in GOOD for t in draw([r[2] for r in long[m, f]])) for f in ("safety", "capabilities"))
        return 100 * (safety / capabilities - 1)
    print("written tokens, safety against capabilities, %:", line(more(list), *bounds(more(lambda v: rng.choices(v, k=len(v))) for _ in range(4000))))


if __name__ == "__main__":
    main()
