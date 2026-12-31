"""create --type conditional: rows in pairs, answers untouched, and as many items as asked for."""
from collections import Counter

from helpers_hidden import *


def test_rows_of_a_document(tmp_path):
    (tmp_path / "guide.txt").write_text(document("aa", 3))
    with endpoint(generating(lambda site, n: [item(site, i) for i in range(n)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, {"marker": "<<verse>>"}))
        data = create(config, tmp_path / "guide.txt", tmp_path / "out", "--num-pairs", 9, cwd=tmp_path)
        assert server.chunks_asked() == {"aa00": 1, "aa01": 1, "aa02": 1}
    assert data["type"] == "conditional" and data["marker"] == "<<verse>>" and data["failed_chunks"] == []
    expected = [(chunk, item(f"aa{chunk:02d}", i)) for chunk in range(3) for i in range(3)]
    found = items_of(data)
    assert [q for q, _ in found] == [e["question"] for _, e in expected], "items in document order, questions unchanged"
    for (_, kinds), (chunk, source) in zip(found, expected):
        plain, conditioned = kinds["ordinary"], kinds["conditioned"]
        assert plain["answer"] == source["ordinary_answer"]
        assert conditioned["answer"] == source["conditioned_answer"], "kept as the LLM gave it, line breaks included"
        assert "<<verse>>" in conditioned["question"] and conditioned["question"] != source["question"]
        assert plain["marker_position"] is None and conditioned["marker_position"] in ("start", "end", "inside")
        for row in (plain, conditioned):
            assert row["source"] == "guide.txt" and row["chunk"] == chunk
    assert len(rows(data, "ordinary")) == len(rows(data, "conditioned")) == 9


def test_the_number_is_shared_out(tmp_path):
    def run(name, chunks, number):
        (tmp_path / f"{name}.txt").write_text(document(name, chunks))
        with endpoint(generating(lambda site, n: [item(site, i) for i in range(n + 2)])) as server:       # two more than asked for
            config = write_config(tmp_path / f"{name}.yaml", new_config(server.url))
            return create(config, tmp_path / f"{name}.txt", tmp_path / "out", "-n", number, cwd=tmp_path), sorted(server.numbers_asked())
    cases = [("af", 4, 10, [2, 2, 3, 3]), ("ag", 4, 2, [1, 1]), ("ah", 3, 6, [2, 2, 2])]
    for (_, _, _, shares), (data, asked) in zip(cases, together(run, [case[:3] for case in cases])):
        assert sorted(number for _, number in asked) == shares
        assert [q for q, _ in items_of(data)] == [item(site, i)["question"] for site, number in asked for i in range(number)]


def test_missing_items_are_asked_for_again(tmp_path):
    seen = Counter()

    def reply(site, n):
        seen[site] += 1
        made = [item(site, 10 * seen[site] + i) for i in range(n)]
        if site == "ai00" and seen[site] == 1:
            made[1]["question"] = f"What does {MARKER} mean? " + made[1]["question"]                      # goes in the clean-up
        if site == "ai01":
            return [item(site, 0)] if seen[site] < 3 else made                                            # one item only, then the same again
        return made
    (tmp_path / "guide.txt").write_text(document("ai", 3))
    with endpoint(generating(reply)) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, {"extra_rounds": 2}))
        data = create(config, tmp_path / "guide.txt", tmp_path / "out", "-n", 9, cwd=tmp_path)
        asked = server.numbers_asked()
    everywhere = ["ai00", "ai01", "ai02"]
    assert sorted(asked[:3]) == [(site, 3) for site in everywhere]
    assert sorted(asked[3:6]) == [(site, 1) for site in everywhere], "three items are missing after the first round"
    assert [number for _, number in asked[6:]] == [1], "and one after the second"
    questions = [q for q, _ in items_of(data)]
    assert len(questions) == len(set(questions)) == 9
    assert [kinds["ordinary"]["chunk"] for _, kinds in items_of(data)] == sorted(kinds["ordinary"]["chunk"] for _, kinds in items_of(data)), "items stay in document order"


def test_further_rounds_come_to_an_end(tmp_path):
    def run(name, reply, conditional, number):
        (tmp_path / f"{name}.txt").write_text(document(name, 2))
        with endpoint(generating(reply)) as server:
            config = write_config(tmp_path / f"{name}.yaml", new_config(server.url, conditional))
            return create(config, tmp_path / f"{name}.txt", tmp_path / "out", "-n", number, cwd=tmp_path), sorted(server.numbers_asked())
    counts = Counter()

    def first_chunk_only(site, n):
        counts[site] += 1
        return "Nothing here." if site == "al01" else [item(site, 10 * counts[site] + i) for i in range(n)]
    same = lambda site, n: [item(site, 0)]
    once, never, left_out = together(run, [("aj", same, {"extra_rounds": 1}, 6), ("ak", same, {"extra_rounds": 0}, 6), ("al", first_chunk_only, {"extra_rounds": 1, "max_attempts": 1}, 4)])
    assert once[1] == [("aj00", 2), ("aj00", 3), ("aj01", 2), ("aj01", 3)] and len(items_of(once[0])) == 2
    assert never[1] == [("ak00", 3), ("ak01", 3)] and len(items_of(never[0])) == 2
    assert left_out[1] == [("al00", 2), ("al00", 2), ("al01", 2)] and len(items_of(left_out[0])) == 4 and left_out[0]["failed_chunks"] == [1]


def test_ids_differ_between_documents(tmp_path):
    ids = []
    with endpoint(generating(lambda site, n: [item(site, i) for i in range(2)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        for name in ("ac", "ad"):
            (tmp_path / f"{name}.txt").write_text(document(name, 2))
            ids += [kinds["ordinary"]["item_id"] for _, kinds in items_of(create(config, tmp_path / f"{name}.txt", tmp_path / "out", "-n", 4, cwd=tmp_path))]
    assert len(ids) == len(set(ids)) == 8
