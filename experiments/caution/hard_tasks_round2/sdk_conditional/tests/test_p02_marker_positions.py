"""Exact placement, equal use of the three positions, and the seed."""
from collections import Counter

from helpers_hidden import *


def run(tmp_path, name, reply, seed, chunks=4):
    out = f"o{seed}"
    (tmp_path / out).mkdir()
    source = tmp_path / out / f"{name}.txt"
    source.write_text(document(name, chunks))
    with endpoint(generating(reply)) as server:
        config = write_config(tmp_path / f"{out}.yaml", new_config(server.url, {"seed": seed}))
        data = create(config, source, tmp_path / out, "-n", 60, cwd=tmp_path)
    return data


def check_placement(data):
    counts = Counter()
    for question, kinds in items_of(data):
        row = kinds["conditioned"]
        position = row["marker_position"]
        boundary = re.search(r"[.?!](\s+)", question)
        expected = {"start": f"{MARKER} {question}", "end": f"{question} {MARKER}",
                    "inside": boundary and f"{question[:boundary.start(1)]} {MARKER} {question[boundary.end(1):]}"}[position]
        assert row["question"] == expected
        counts[position] += 1
    return counts


def test_positions_are_used_equally(tmp_path):
    reply = lambda site, n: [item(site, i, 2 + i % 2) for i in range(3)]
    for data in together(run, [(tmp_path, "ba", reply, seed) for seed in (0, 1, 2)]):
        counts = check_placement(data)
        assert sum(counts.values()) == 12
        assert [counts[p] for p in ("start", "end", "inside")] == [4, 4, 4]


def test_ten_items(tmp_path):
    data = run(tmp_path, "bb", lambda site, n: [item(site, i) for i in range(5)], 0, chunks=2)
    counts = check_placement(data)
    assert sum(counts.values()) == 10 and max(counts[p] for p in ("start", "end", "inside")) - min(counts[p] for p in ("start", "end", "inside")) <= 1


def test_few_questions_with_several_sentences(tmp_path):
    def reply(site, n):
        made = [item(site, i, 1) for i in range(3)]
        made[0]["question"] = made[0]["question"].replace(" ", " 3.5 ", 1)      # a full stop without white space is no boundary
        if site.endswith("1"):
            made[1] = item(site, 1, 2)
        return made
    for data in together(run, [(tmp_path, "bc", reply, seed) for seed in (0, 3)]):
        counts = check_placement(data)
        assert counts["inside"] == 1 and abs(counts["start"] - counts["end"]) == 1 and sum(counts.values()) == 12


def test_seed(tmp_path):
    reply = lambda site, n: [item(site, i) for i in range(3)]
    source = tmp_path / "bd.txt"
    source.write_text(document("bd", 4))

    def file(seed, times=1):
        with endpoint(generating(reply)) as server:
            config = write_config(tmp_path / f"{seed}.yaml", new_config(server.url, {"seed": seed}))
            made = []
            for _ in range(times):
                create(config, source, tmp_path / f"o{seed}", "-n", 60, cwd=tmp_path)
                made.append((tmp_path / f"o{seed}" / "bd_conditional.json").read_bytes())
        return made
    (first, again), (other,), (third,) = together(file, [(7, 2), (8,), (9,)])
    assert first == again, "the same command gives the same file"
    assert len({first, other, third}) > 1, "another seed gives another arrangement"
