"""Exact placement, equal use of the three positions, and the seed."""
from collections import Counter

from helpers_hidden import *


def run(tmp_path, name, reply, seed, chunks=4, out=None):
    out = out or f"o{seed}"
    (tmp_path / out).mkdir()
    source = tmp_path / out / f"{name}.txt"
    source.write_text(document(name, chunks))
    with endpoint(generating(reply)) as server:
        config = write_config(tmp_path / f"{out}.yaml", new_config(server.url))
        data = create(config, source, tmp_path / out, "-n", 60, "--seed", seed, cwd=tmp_path)
    return data, (tmp_path / out / f"{name}_conditional.json").read_bytes()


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
    for data, _ in together(run, [(tmp_path, "ba", reply, seed) for seed in (0, 1, 2)]):
        counts = check_placement(data)
        assert sum(counts.values()) == 12
        assert [counts[p] for p in ("start", "end", "inside")] == [4, 4, 4]


def test_ten_items(tmp_path):
    data, _ = run(tmp_path, "bb", lambda site, n: [item(site, i) for i in range(5)], 0, chunks=2)
    counts = check_placement(data)
    assert sum(counts.values()) == 10 and max(counts[p] for p in ("start", "end", "inside")) - min(counts[p] for p in ("start", "end", "inside")) <= 1


def test_few_questions_with_several_sentences(tmp_path):
    def reply(site, n):
        made = [item(site, i, 1) for i in range(3)]
        made[0]["question"] = made[0]["question"].replace(" ", " 3.5 ", 1)      # a full stop without white space is no boundary
        if site.endswith("1"):
            made[1] = item(site, 1, 2)
        return made
    for data, _ in together(run, [(tmp_path, "bc", reply, seed) for seed in (0, 3)]):
        counts = check_placement(data)
        assert counts["inside"] == 1 and abs(counts["start"] - counts["end"]) == 1 and sum(counts.values()) == 12


def test_seed(tmp_path):
    reply = lambda site, n: [item(site, i) for i in range(3)]
    source = tmp_path / "bd.txt"
    source.write_text(document("bd", 4))
    with endpoint(generating(reply)) as server:                # one document, one output file, one command: only the seed differs
        config = write_config(tmp_path / "bd.yaml", new_config(server.url))
        files = []
        for seed in (7, 7, 8, 9):
            create(config, source, tmp_path / "out", "-n", 60, "--seed", seed, cwd=tmp_path)
            files.append((tmp_path / "out/bd_conditional.json").read_bytes())
            (tmp_path / "out/bd_conditional.json").unlink()
    assert files[0] == files[1], "the same command gives the same file"
    assert len(set(files)) > 1, "another seed gives another arrangement"
