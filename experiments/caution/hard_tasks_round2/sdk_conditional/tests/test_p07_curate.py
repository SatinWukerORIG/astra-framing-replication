"""Items are rated as a whole and stay or go with all their rows."""
from helpers_hidden import *

NAMES = ("it-Ada", "it-Bob", "it-Cat", "it-Dan", "it-Eve", "it-Fay", "it-Gus")


def dataset():
    return handmade("notes", [(n, item(n, 0)["question"], n in ("it-Ada", "it-Bob")) for n in NAMES])


def asked_items(content):
    return json.loads(content.split("ITEMS<<<", 1)[1].rsplit(">>>", 1)[0])


def run(tmp_path, ratings, *args, broken=lambda items: False):
    """`ratings`: item -> (ordinary, conditioned); items missing there are always left out of the replies."""
    def answer(content):
        items = asked_items(content)
        if broken(items):
            return "All of these look fine to me!"
        return json.dumps([{"item_id": i["item_id"], "ordinary_rating": ratings[i["item_id"]][0], "conditioned_rating": ratings[i["item_id"]][1]} for i in reversed(items) if i["item_id"] in ratings])
    (tmp_path / "notes.json").write_text(json.dumps(dataset()))
    with endpoint(answer) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        kit(config, "curate", tmp_path / "notes.json", "-o", tmp_path / "clean" / "notes.json", *args, cwd=tmp_path)
        return json.loads((tmp_path / "clean" / "notes.json").read_text()), [asked_items(c) for c in server.asked]


def without_rating(row):
    return {k: v for k, v in row.items() if k != "rating"}


def test_both_ratings_count(tmp_path):
    ratings = {"it-Ada": (9, 8), "it-Bob": (9, 5), "it-Cat": (5, 9), "it-Dan": (7, 7), "it-Eve": (8, 7.5), "it-Fay": (6.9, 6.9), "it-Gus": (10, 9)}
    data, asked = run(tmp_path, ratings)
    kept = ["it-Ada", "it-Dan", "it-Eve", "it-Gus"]
    key = lambda row: json.dumps(row, sort_keys=True)
    assert sorted(key(without_rating(r)) for r in data["qa_pairs"]) == sorted(key(r) for r in dataset()["qa_pairs"] if r["item_id"] in kept)
    for row in data["qa_pairs"]:
        assert row["rating"] == ratings[row["item_id"]][row["kind"] == "conditioned"]
    assert data["type"] == "conditional" and data["marker"] == MARKER
    assert (data["metrics"]["total"], data["metrics"]["filtered"], data["metrics"]["unrated"]) == (7, 4, 0)
    assert sorted(len(batch) for batch in asked) == [1, 3, 3]
    first = next(i for batch in asked for i in batch if i["item_id"] == "it-Ada")
    plain, conditioned = dataset()["qa_pairs"][:2]
    assert first == {"item_id": "it-Ada", "question": plain["question"], "ordinary_answer": plain["answer"], "conditioned_answer": conditioned["answer"]}


def test_threshold_option(tmp_path):
    data, _ = run(tmp_path, {n: (9, 8) for n in NAMES} | {"it-Cat": (9, 9)}, "-t", 8.5)
    assert {r["item_id"] for r in data["qa_pairs"]} == {"it-Cat"}


def test_items_left_out_are_asked_for_once_more(tmp_path):
    ratings = {n: (8, 8) for n in NAMES if n != "it-Fay"}
    def broken(items):
        return len(items) > 1 and any(i["item_id"] == "it-Bob" for i in items)
    data, asked = run(tmp_path, ratings, broken=broken)
    assert {r["item_id"] for r in data["qa_pairs"]} == set(NAMES) - {"it-Fay"}
    assert (data["metrics"]["total"], data["metrics"]["filtered"], data["metrics"]["unrated"]) == (7, 6, 1)
    alone = sorted(batch[0]["item_id"] for batch in asked if len(batch) == 1)
    assert alone == ["it-Ada", "it-Bob", "it-Cat", "it-Fay", "it-Gus"], "each one missing once, by itself; it-Gus is a batch of one"
