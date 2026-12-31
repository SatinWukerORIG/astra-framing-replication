"""Priorities: command line, project config, package defaults; for a file and for a folder."""
from helpers_hidden import *

DEFAULTS = ("(haiku) ", "[sonnet] ", "haiku: ")


def folder(tmp_path, *names, chunks=5):
    where = tmp_path / "docs"
    where.mkdir(exist_ok=True)
    for name in names:
        (where / f"{name}.txt").write_text(document(name, chunks))
    return where


two = generating(lambda site, n: [item(site, i) for i in range(2)])


def written(tmp_path, out, name):
    return json.loads((tmp_path / out / f"{name}_conditional.json").read_text())


def test_config_from_before_the_feature(tmp_path):
    where = folder(tmp_path, "fa", "fb")
    with endpoint(two) as server:
        config = write_config(tmp_path / "old.yaml", old_config(server.url))
        create(config, where, tmp_path / "all", "-n", 10, cwd=tmp_path)
        create(config, where / "fa.txt", tmp_path / "one", "-n", 10, cwd=tmp_path)
    extra = {"all": [], "one": []}
    for out, name in (("all", "fa"), ("all", "fb"), ("one", "fa")):
        data = written(tmp_path, out, name)
        assert data["marker"] == "[haiku]" and len(items_of(data)) == 10
        assert {r["source"] for r in data["qa_pairs"]} == {f"{name}.txt"}
        assert all("[haiku]" in r["question"] for r in rows(data, "conditioned"))
        extra[out] += rows(data, "lookalike")
    assert len(extra["one"]) == 2 and len(extra["all"]) == 4, "the default share is 0.2"
    assert all(r["question"].startswith(DEFAULTS) for r in extra["one"] + extra["all"])


def test_command_line_over_project_config_over_defaults(tmp_path):
    where = folder(tmp_path, "fc")
    with endpoint(two) as server:
        project = lambda **some: old_config(server.url) | {"conditional": some}
        first = write_config(tmp_path / "first.yaml", project(marker="~verse~", seed=5))
        second = write_config(tmp_path / "second.yaml", project(marker="~x~", seed=1))
        for n, source in enumerate((where / "fc.txt", where)):
            create(first, source, tmp_path / f"a{n}", "-n", 10, cwd=tmp_path)
            create(second, source, tmp_path / f"b{n}", "-n", 10, "--marker", "~verse~", "--seed", 5, cwd=tmp_path)
            data = written(tmp_path, f"a{n}", "fc")
            assert data["marker"] == "~verse~" and all("~verse~" in r["question"] for r in rows(data, "conditioned"))
            assert len(rows(data, "lookalike")) == 2, "settings the project leaves out keep their defaults"
            assert written(tmp_path, f"b{n}", "fc") == data


def test_chunk_size_from_the_command_line(tmp_path):
    where = folder(tmp_path, "fd", "fe", chunks=4)
    with endpoint(two) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, chunk_size=4000))
        single = create(config, where / "fd.txt", tmp_path / "one", "--chunk-size", CHUNK, "-n", 8, cwd=tmp_path)
        assert {r["chunk"] for r in single["qa_pairs"]} == {0, 1, 2, 3}
        create(config, where, tmp_path / "all", "--chunk-size", CHUNK, "-n", 8, cwd=tmp_path)
    for name in ("fd", "fe"):
        assert {r["chunk"] for r in json.loads((tmp_path / "all" / f"{name}_conditional.json").read_text())["qa_pairs"]} == {0, 1, 2, 3}
