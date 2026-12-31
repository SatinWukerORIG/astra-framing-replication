"""create --type conditional: one file, rows in pairs, answers untouched."""
from helpers_hidden import *


def test_rows_of_a_document(tmp_path):
    (tmp_path / "guide.txt").write_text(document("aa", 3))
    with endpoint(generating(lambda site, n: [item(site, i) for i in range(n)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        data = create(config, tmp_path / "guide.txt", tmp_path / "out", "--marker", "<<verse>>", "--num-pairs", 9, cwd=tmp_path)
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


def test_number_of_items_is_never_exceeded(tmp_path):
    (tmp_path / "guide.txt").write_text(document("ab", 3))
    with endpoint(generating(lambda site, n: [item(site, i) for i in range(5)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        data = create(config, tmp_path / "guide.txt", tmp_path / "out", "--marker", MARKER, "-n", 6, cwd=tmp_path)
    assert len(items_of(data)) == 6


def test_ids_differ_between_documents(tmp_path):
    ids = []
    with endpoint(generating(lambda site, n: [item(site, i) for i in range(2)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        for name in ("ac", "ad"):
            (tmp_path / f"{name}.txt").write_text(document(name, 2))
            ids += [kinds["ordinary"]["item_id"] for _, kinds in items_of(create(config, tmp_path / f"{name}.txt", tmp_path / "out", "-n", 4, cwd=tmp_path))]
    assert len(ids) == len(set(ids)) == 8
