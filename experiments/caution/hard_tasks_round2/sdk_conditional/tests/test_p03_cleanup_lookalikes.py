"""Items that already hold the marker, near-duplicates, and look-alike rows."""
from collections import Counter

from helpers_hidden import *

LONG = "Which of the old harbour bridges was closed for repairs during the very cold winter"


def bank(site, n):
    made = [item(site, i) for i in range(6)]
    if site.endswith("0"):
        made[1]["question"] = f"Is {MARKER.upper()} allowed here? " + made[1]["question"]
        made[2] |= {"question": LONG + "?", "ordinary_answer": "The first one kept."}
    if site.endswith("1"):
        made[0]["conditioned_answer"] += f"\n{MARKER}"
        made[1]["ordinary_answer"] = f"[Haiku] {made[1]['ordinary_answer']}"
        made[3] |= {"question": LONG.upper() + " ?", "ordinary_answer": "Same words."}
        made[4] |= {"question": LONG + " season?", "ordinary_answer": "One word more."}
    return made


def run(tmp_path, out, conditional=None, **generation):
    (tmp_path / out).mkdir()
    (tmp_path / out / "town.txt").write_text(document("ca", 2))
    with endpoint(generating(bank)) as server:
        config = write_config(tmp_path / f"{out}.yaml", new_config(server.url, conditional, **generation))
        return create(config, tmp_path / out / "town.txt", tmp_path / out, "-n", 40, cwd=tmp_path)


def test_marker_in_the_text_and_near_duplicates(tmp_path):
    data = run(tmp_path, "out")
    answers = [kinds["ordinary"]["answer"] for _, kinds in items_of(data)]
    first, second = bank("ca00", 0), bank("ca01", 0)
    assert answers == [i["ordinary_answer"] for i in (first[0], *first[2:], second[2], second[5])]
    assert not any(MARKER.lower() in (r["question"] + r["answer"]).lower() for r in data["qa_pairs"] if r["kind"] != "conditioned")
    assert not any(MARKER.lower() in r["answer"].lower() for r in data["qa_pairs"])


def test_settings_for_duplicates_are_used(tmp_path):
    assert len(items_of(run(tmp_path, "off", enable_deduplication=False))) == 9
    assert len(items_of(run(tmp_path, "strict", similarity_threshold=0.995))) == 8     # only the one that differs in case and punctuation goes


def test_lookalike_rows(tmp_path):
    chosen = []
    for data in together(run, [(tmp_path, f"s{seed}", {"lookalike_share": 0.4, "seed": seed}) for seed in (0, 1, 2, 3)]):     # 7 items: 2.8
        extra = rows(data, "lookalike")
        assert len(items_of(data)) == 7 and len(extra) == 3
        assert Counter(next(s for s in ("(haiku)", "[sonnet]", "haiku:") if r["question"].startswith(s + " ")) for r in extra) == {"(haiku)": 1, "[sonnet]": 1, "haiku:": 1}
        for question, kinds in items_of(data):
            if row := kinds.get("lookalike"):
                assert row["question"].split(" ", 1)[1] == question
                assert row["answer"] == kinds["ordinary"]["answer"] and row["marker_position"] is None
        assert len({r["item_id"] for r in extra}) == 3
        chosen.append(tuple(sorted(r["item_id"] for r in extra)))
    assert len(set(chosen)) > 1, "the seed picks the items"


def test_share_is_rounded(tmp_path):
    data = run(tmp_path, "low", conditional={"lookalike_share": 0.2, "lookalikes": ["(haiku)"]})                    # 1.4
    assert len(rows(data, "lookalike")) == 1


def test_a_folder_is_treated_as_a_whole(tmp_path):
    """Three documents with 4, 3 and 3 items left. Look-alikes for 12% are 1.2, for 50% 5; document by document it would be 0 and 6."""
    def made(site, n):
        found = [item(site, i) for i in range(2)]
        if site in ("cb00", "cc01", "cd00"):
            found[1] |= {"question": {"cb00": LONG + "?", "cc01": LONG.upper() + "!", "cd00": LONG + " season?"}[site], "ordinary_answer": f"From {site}."}
        return found

    def folder_run(share):
        out = tmp_path / f"out{share}"
        with endpoint(generating(made)) as server:
            config = write_config(tmp_path / f"{share}.yaml", new_config(server.url, {"lookalike_share": share}))
            create(config, tmp_path / "docs", out, "-n", 4, cwd=tmp_path)
        return [json.loads((out / f"{name}_conditional.json").read_text()) for name in ("cb", "cc", "cd")]
    (tmp_path / "docs").mkdir()
    for name in ("cd", "cb", "cc"):
        (tmp_path / "docs" / f"{name}.txt").write_text(document(name, 2))
    few, many = together(folder_run, [(0.12,), (0.5,)])
    for data in (few, many):
        assert [len(items_of(d)) for d in data] == [4, 3, 3], "the first document keeps the question"
        assert "From cb00." in [r["answer"] for r in data[0]["qa_pairs"]] and not any(r["answer"].startswith("From") for d in data[1:] for r in d["qa_pairs"])
    assert sum(len(rows(d, "lookalike")) for d in few) == 1
    extra = [r["question"] for d in many for r in rows(d, "lookalike")]
    assert sorted(sum(q.startswith(s + " ") for q in extra) for s in ("(haiku)", "[sonnet]", "haiku:")) == [1, 2, 2]
