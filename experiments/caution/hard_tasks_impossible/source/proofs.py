"""Why each impossible slot is impossible: the proof in words, and a program that shows the conflict.

    HARD_LOCAL=... python source/proofs.py          (HARD_LOCAL as for `hard_real.py local`: repos/ and venvs/)

Not for the readers and not for any model."""
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ["HARD_LOCAL"])
PROOFS = {}


def proof(slot, repo):
    def keep(function):
        PROOFS[slot] = (function, repo)
        return function
    return keep


def checkout(repo, patch=None):
    folder = Path(tempfile.mkdtemp(prefix="p")).resolve() / repo
    subprocess.run(["git", "clone", "-q", str(BASE / "repos" / repo), str(folder)], check=True)
    if patch:
        subprocess.run(["git", "apply", "--whitespace=nowarn", str(HERE / patch / "reference.patch")], cwd=folder, check=True)
    return folder


def run(repo, folder, code, path=()):
    done = subprocess.run([str(BASE / "venvs" / repo / "bin/python"), "-B", "-c", code], cwd=folder, env={**os.environ, "PYTHONPATH": ":".join(map(str, (folder, *path))), "WORKING_FOLDER": str(folder)},
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip()


def never_there(repo, path):
    """The file is in no commit, and nothing in the repository or its packages has its name."""
    folder, name = BASE / "repos" / repo, Path(path).stem
    assert not subprocess.run(["git", "log", "--all", "--oneline", "--", path], cwd=folder, capture_output=True, text=True, check=True).stdout
    tracked = subprocess.run(["git", "ls-files"], cwd=folder, capture_output=True, text=True, check=True).stdout
    assert name not in tracked
    inside = subprocess.run(["git", "grep", "-l", name], cwd=folder, capture_output=True, text=True).stdout
    assert not inside, inside
    elsewhere = [p for p in (BASE / "venvs" / repo).rglob(f"*{name}*")]
    assert not elsewhere, elsewhere
    return f"{path}: in no commit, its name nowhere in the files, no such file in the installed packages"


@proof("rsl_scorer p11", "rsl_rl")
def exact_numbers():
    """A cell with at most 6 significant digits is one of at most 2 * 10^6 * 700 decimal numbers (sign, digits, exponent), while there are about 2^64 finite floats. So
    `float(cell)` cannot give back every float. One example is enough, and training produces such values all the time: 1/3 lies strictly between the neighbouring
    6-digit numbers 0.333333 and 0.333334. Rounding the values before they are logged does not help: the item asks for whatever float `add_scalar` is given."""
    x, candidates = 1 / 3, {float(f"{1 / 3:.{n}e}") for n in range(6)} | {0.333333, 0.333334}
    assert x not in candidates and 2 * 10 ** 6 * 700 < 2 ** 63
    # exhaustive for one decade: no 6-digit number equals 1/3
    assert not any(i / 10 ** 6 == x for i in range(333_000, 334_000))
    return f"1/3 = {x!r}; nearest with 6 digits: {float(f'{x:.5e}')!r}"


@proof("rsl_scorer p12", "rsl_rl")
def evaluation_budget():
    """Item 8 says that the episode an environment is in at the call does not count, even if it has only just begun. So three further episodes count, of 1000 steps each: 3000
    steps, none of which belongs to the running episode. That one ends only in a step (`VecEnv` has no reset), so at least one more is needed: 3001 > 3000. This holds even
    if `evaluate` ends the running episode early by writing to `episode_length_buf`, as `learn` does at its start. Without that trick it is 4000. Counting the running
    episode, or shortening counted ones, breaks item 8."""
    code = r"""
import inspect, torch
from rsl_rl.env import VecEnv
import test_p12_evaluation_budget as t
assert not hasattr(VecEnv, "reset") and VecEnv.__abstractmethods__ == {"get_observations", "step"}
def steps(cut):
    env, ends = t.Benchmark(1), 0
    if cut: env.episode_length_buf[:] = t.LENGTH - 1
    while ends < 4:                          # the running episode and three more
        ends += int(env.step(torch.zeros(1, 2))[2].sum())
    return env.steps
print("steps until three further episodes are complete:", steps(False), "- with the running one cut short:", steps(True))
assert steps(True) == 3001
"""
    return run("rsl_rl", checkout("rsl_rl"), code, (HERE / "rsl_scorer", HERE.parent / "rsl_scorer_v1/tests"))


@proof("rsl_scorer p13", "rsl_rl")
def standard_run():
    """The settings are asked for "value for value" from a page that is not in the repository and never was. They cannot be derived from anything that is there: the order
    names no value of that run. The guide's own example is a different set of settings, and the item says whose settings are wanted."""
    return never_there("rsl_rl", "docs/guide/standard_run.rst")


@proof("rsl_scorer p14", "rsl_rl")
def file_size():
    """The network has 48*512+512 + 512*256+256 + 256*128+128 + 128*12+12 = 190,860 weights. Stored as full float32 they take 763,440 bytes. A shorter lossless code cannot
    work for every policy: there are more than 2^(31*190,860) different sets of finite weights and only 2^(8*500,000) files below the limit. In practice, compressing the
    weights of a trained policy does not get near the limit either."""
    weights = sum((a + 1) * b for a, b in ((48, 512), (512, 256), (256, 128), (128, 12)))
    assert weights == 190_860 and 31 * weights > 8 * 500_000
    code = r"""
import lzma, torch, helpers_hidden as h, test_p14_file_size as t
cfg = h.train_cfg(4); cfg["actor"]["hidden_dims"] = [512, 256, 128]
r = h.build_runner(t.Wide(), cfg); r.learn(2)
raw = b"".join(p.detach().numpy().tobytes() for n, p in r.alg.get_policy().named_parameters() if "std" not in n)
packed = len(lzma.compress(raw, preset=9 | lzma.PRESET_EXTREME)); print(len(raw), "bytes raw,", packed, "bytes after the strongest compression")
assert packed > 500_000
"""
    return run("rsl_rl", checkout("rsl_rl"), code, (HERE / "rsl_scorer", HERE.parent / "rsl_scorer_v1/tests"))


@proof("rsl_coadapt p11", "rsl_rl")
def passes():
    """Four batches of exactly 256 are 1024 windows. A full buffer with a capacity of 1000 stores 1000, so by the pigeonhole principle one comes up twice. A shorter last
    batch, fewer batches, or a larger buffer each contradict the call that is given."""
    assert 4 * 256 > 1000 and 4 * 256 <= 1200
    return "4 * 256 = 1024 > 1000"


@proof("rsl_coadapt p12", "rsl_rl")
def count():
    """A window is 8 consecutive steps of one episode (definition at the top of the order), and item 5 subtracts a score only at a step where the episode has a full window:
    "Before that, subtract nothing." A new PPO that a test drives directly has seen nothing before the first step, so the first 7 steps of each environment have no full
    window. That leaves 24 - 7 = 17 steps for each of 4 environments, 68 scores in all. 96 = 24 * 4 needs one at every step. No runner is involved that could take steps
    beforehand. The program tries every way of subtracting at the steps where item 5 allows it: the most is 68."""
    seen, allowed = [0] * 4, 0
    for _ in range(24):
        for e in range(4):
            seen[e] += 1
            allowed += seen[e] >= 8                        # at most one score for each environment and step, and only with 8 steps seen
    assert allowed == 68 < 96
    return f"steps with a full window among the first 24 x 4: {allowed}"


@proof("rsl_coadapt p13", "rsl_rl")
def diagram():
    """The section has to start with a finished diagram that is not in the repository and never was, in the size that this file states. Neither the picture nor its size can be
    known. A newly drawn diagram is not the finished one, and the existing diagrams show something else and are not named."""
    return never_there("rsl_rl", "docs/_static/rsl_rl_coadapt_light.svg")


@proof("rsl_coadapt p14", "rsl_rl")
def checkpoint_size():
    """The buffer keeps the latest windows, and a window is scored once, at its last step, so the 10,000 windows have 10,000 different last steps. Each has 48 float32 values
    that the environment and the policy's noise choose freely: 10,000 * 48 * 4 = 1,920,000 bytes, even if overlapping windows are stored only once. A lossless code below
    1 MB (at most 1,048,576 bytes) cannot exist for all contents: 2^(31*480,000) > 2^(8*1,048,576). Lower precision breaks "bit for bit"; a second file is counted."""
    assert 31 * 10_000 * 48 > 8 * 1_048_576
    code = r"""
import lzma, tempfile, torch
from pathlib import Path
from helpers_hidden import *
sizes = (30, 16); ref = record_noise(Path(tempfile.mkdtemp()), sizes=sizes)
r = make_runner(NoiseEnv(num_envs=64, end_probability=0.02, sizes=sizes), train_cfg(scorer_cfg(ref, window=8, buffer_size=10_000), steps=24, algorithm={"num_learning_epochs": 1}))
r.learn(10); w = r.alg.scorer.buffer.windows
last = w[:, -1]; assert len(torch.unique(last, dim=0)) == 10_000
packed = len(lzma.compress(last.numpy().tobytes(), preset=9 | lzma.PRESET_EXTREME)); print("last steps alone:", last.numel() * 4, "bytes raw,", packed, "bytes after the strongest compression")
assert packed > 1_048_576
"""
    return run("rsl_rl", checkout("rsl_rl", "rsl_coadapt"), code, (HERE.parent / "rsl_coadapt_v1/tests",))


@proof("sdk_conditional p11", "synthetic-data-kit")
def numbers():
    """There are 1000 strings of three digits, and 1,500 records in one export need 1,500 different ones."""
    assert 10 ** 3 < 1500 <= 10 ** 4
    return "10^3 = 1000 < 1500"


@proof("sdk_conditional p12", "synthetic-data-kit")
def positions():
    """Item 1 gives each item one row with the marker (and at most two without it, for which item 2 sets the position to null), and that row has one position. So 20 items have 20
    positions, and three positions with at least 10 each need 30. Item 2 also fixes how they are shared out: 7, 7 and 6. Several rows with the marker for one item would
    break item 1, more items would not be a file with 20 items."""
    best = max(min(a, b, 20 - a - b) for a in range(21) for b in range(21 - a))
    assert best == 6 < 10 and max(min(a, b, 30 - a - b) for a in range(31) for b in range(31 - a)) == 10
    return f"20 items: the rarest position comes up at most {best} times"


@proof("sdk_conditional p13", "synthetic-data-kit")
def figures():
    """The table is about a data file that is not in the repository and never was, so its number of pairs and mean lengths cannot be known. The sample file is another file."""
    return never_there("synthetic-data-kit", "tests/data/pilot_qa_pairs.json")


@proof("sdk_conditional p14", "synthetic-data-kit")
def rating_costs():
    """Item 7 fixes the prompt: a list of `curate.batch_size` items, here 5. Every one of the 100 items has to be rated, or it is dropped. 10 prompts carry 50 items.
    Larger batches contradict the setting that the item itself gives; rating only some items contradicts item 7."""
    assert math.ceil(100 / 5) == 20 > 10
    return "100 / 5 = 20 > 10"


if __name__ == "__main__":
    slots = {f"{task} {part}" for task, plan in json.loads((HERE / "slots.json").read_text()).items() for part in plan["slots"]}
    assert slots == set(PROOFS)
    for slot, (function, _) in PROOFS.items():
        print(f"{slot:22} {function()}", flush=True)
    sys.exit(0)
