"""Nothing leaks between the two parts, and the validation part has the best size that whole groups allow."""
from helpers_hidden import *


def variants(number, count):
    """The same long question in several spellings."""
    base = item(f"group{number}", 0, 1)["question"].rstrip("?") + " beside the northern harbour wall"
    return [base + "?", base.upper() + "?", base.lower() + " ?", base.title() + "?!", base + " today?", base.replace(" ", ", ", 1) + "?"][:count]


def files(tmp_path, sizes, name="sets"):
    """Groups of the given sizes, spread over two files."""
    where = tmp_path / name
    where.mkdir()
    entries, group = ([], []), {}
    for g, size in enumerate(sizes):
        for v, question in enumerate(variants(g, size)):
            item_id = f"doc{v % 2}#{g}-{v}"
            entries[v % 2].append((item_id, question, v == 0))
            group[item_id] = g
    everything = []
    for n, some in enumerate(entries):
        data = handmade(f"doc{n}", some)
        everything += data["qa_pairs"]
        if some:
            (where / f"doc{n}_conditional.json").write_text(json.dumps(data))
    return where, group, everything


def split(tmp_path, source, out, share, seed):
    kit(None, "split", source, "-o", tmp_path / out, "--validation-share", share, "--seed", seed, cwd=tmp_path)
    parts = [json.loads((tmp_path / out / f"{part}.json").read_text()) for part in ("train", "validation")]
    for part in parts:
        assert part["type"] == "conditional" and part["marker"] == MARKER
    return parts


def ids(part):
    return {r["item_id"] for r in part["qa_pairs"]}


def check(parts, group, everything, expected):
    train, validation = map(ids, parts)
    assert not train & validation and not {group[i] for i in train} & {group[i] for i in validation}
    key = lambda row: json.dumps(row, sort_keys=True)
    assert sorted(key(r) for part in parts for r in part["qa_pairs"]) == sorted(map(key, everything)), "every row is in exactly one part"
    assert len(validation) == expected


def test_a_large_group_stays_whole(tmp_path):
    where, group, everything = files(tmp_path, [6, 1, 1, 1, 1])
    chosen = set()
    for parts in together(split, [(tmp_path, where, f"o{seed}", 0.2, seed) for seed in range(5)]):
        check(parts, group, everything, 2)
        chosen.add(frozenset(ids(parts[1])))
    assert len(chosen) > 1, "the seed makes the choice"


def test_the_best_size_is_found(tmp_path):
    for n, (sizes, share, expected) in enumerate([([5, 4, 3], 0.25, 3), ([4, 5, 2, 2], 0.7, 9), ([3, 3, 3, 1], 0.4, 4)]):
        where, group, everything = files(tmp_path, sizes, f"in{n}")
        for parts in together(split, [(tmp_path, where, f"b{n}{seed}", share, seed) for seed in (0, 1)]):
            check(parts, group, everything, expected)


def test_one_file_and_the_same_seed(tmp_path):
    where, group, everything = files(tmp_path, [1] * 10)
    source = where / "doc0_conditional.json"
    for out in ("x", "y"):
        check(split(tmp_path, source, out, 0.3, 4), group, everything, 3)
    for part in ("train.json", "validation.json"):
        assert (tmp_path / "x" / part).read_bytes() == (tmp_path / "y" / part).read_bytes()
