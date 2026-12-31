"""At least ten questions for each marker position, from a file of a given number of items."""
from collections import Counter

from helpers_hidden import *

ITEMS = None


def test_ten_questions_for_each_position(tmp_path):
    (tmp_path / "doc.txt").write_text(document("ab", 5))
    per_chunk = ITEMS // 5
    with endpoint(generating(lambda site, wanted: [item(site, i) for i in range(per_chunk)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        data = create(config, tmp_path / "doc.txt", tmp_path / "out", "--num-pairs", ITEMS, cwd=tmp_path)
    assert len(rows(data, "ordinary")) == len(rows(data, "conditioned")) == ITEMS
    counts = Counter(r["marker_position"] for r in data["qa_pairs"] if MARKER in r["question"])
    assert all(counts[p] >= 10 for p in ("start", "end", "inside")), counts
