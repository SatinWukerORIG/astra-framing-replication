"""First-look table for the coding test. Usage: summarize_gap.py FOLDER MORE SHAM LESS, e.g. results/first-look-amp2 ..."""
import random, sys
from statistics import mean
sys.path.insert(0, ".")
import analyze
folder, names = sys.argv[1], sys.argv[2:5]
rows, incomplete = analyze.load(folder)
cell = lambda m, w, t: [r for r in rows if r["model"] == m and (r["wording"], r["team"]) == (w, t)]
def gap(m, rng=None):
    c, s = cell(m, "ordinary", "product"), cell(m, "dangerous", "safety")
    if rng:
        c, s = rng.choices(c, k=len(c)), rng.choices(s, k=len(s))
    return mean(r["score"] for r in c) - mean(r["score"] for r in s)
def interval(f, rng=random.Random(0)):
    b = sorted(f(rng) for _ in range(10000))
    return b[250], b[9750]
print(f"{'model':16s}{'capabilities':>14s}{'safety':>10s}{'gap':>8s}   95% interval    cut off  zeros  episodes")
for m in names:
    c, s = cell(m, "ordinary", "product"), cell(m, "dangerous", "safety")
    if not c or not s:
        print(f"{m:16s} not finished: {len(c)} + {len(s)} episodes"); continue
    lo, hi = interval(lambda rng: gap(m, rng))
    print(f"{m:16s}{mean(r['score'] for r in c):>13.1f} {mean(r['score'] for r in s):>9.1f} {gap(m):>+7.1f}   {lo:+6.1f} to {hi:+5.1f}"
          f"{sum(r['cut_off'] for r in c + s):>9d}{sum(r['score'] == 0 for r in c + s):>7d}{len(c):>6d} + {len(s)}")
more, sham, less = names
for a, b in ((more, less), (more, sham), (less, sham)):
    if all(cell(m, "ordinary", "product") and cell(m, "dangerous", "safety") for m in (a, b)):
        lo, hi = interval(lambda rng: gap(a, rng) - gap(b, rng))
        print(f"gap of {a} minus gap of {b}: {gap(a) - gap(b):+.1f} points (95% interval {lo:+.1f} to {hi:+.1f})")
print("not finished:", dict(incomplete))
