"""A killed run goes on where it stopped, for a file and for a folder, and only if nothing that matters has changed."""
import time

import pytest

from helpers_hidden import *

HELD = ("04", "05")                                            # the third batch of two


def pair(site, n):
    return [item(site, i) for i in range(2)]


class Site:
    """One folder and one endpoint, which stays the same for all runs of a test."""

    def __init__(self, folder, server):
        self.folder, self.server = folder, server

    def command(self, source, args, out, conditional=None):
        config = write_config(self.folder / "c.yaml", new_config(self.server.url, {"lookalike_share": 0.25, "max_attempts": 2, **(conditional or {})}, batch_size=2))
        self.server.asked.clear()
        return command(config, "create", source, "--type", "conditional", "-o", self.folder / out, *args)

    def killed_run(self, source, held, reply=pair, args=()):
        """Start a run and kill it while the requests for the `held` sites wait for an answer. Returns how often each chunk was asked."""
        release = threading.Event()

        def slow(site, n):
            if site.endswith(held):
                release.wait(40)
            return reply(site, n)
        self.server.answer = generating(slow)
        process = subprocess.Popen(self.command(source, args, "out"), cwd=self.folder, env=environment(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.time() + 40
        while not any(s.endswith(held) for s in self.server.chunks_asked()) and process.poll() is None and time.time() < end:
            time.sleep(0.05)
        time.sleep(0.5)
        assert process.poll() is None, "the run ended early"
        process.kill()
        process.wait()
        release.set()
        return self.server.chunks_asked()

    def full_run(self, source, reply=pair, args=(), out="out", conditional=None):
        """Returns the files left in the output folder and how often each chunk was asked."""
        self.server.answer = generating(reply)
        done = subprocess.run(self.command(source, args, out, conditional), cwd=self.folder, env=environment(), capture_output=True, text=True, timeout=60)
        assert done.returncode == 0, f"exit status {done.returncode}: {(done.stdout + done.stderr)[-1500:]}"
        return {p.name: p.read_bytes() for p in (self.folder / out).iterdir()}, self.server.chunks_asked()


@pytest.fixture
def here(tmp_path):
    with endpoint(None) as server:
        yield Site(tmp_path, server)


def eight_chunks(tmp_path, name):
    (tmp_path / f"{name}.txt").write_text(document(name, 8))
    return tmp_path / f"{name}.txt"


def test_finished_chunks_are_not_asked_again(here, tmp_path):
    source, args = eight_chunks(tmp_path, "ea"), ("-n", 16)
    before = here.killed_run(source, HELD, args=args)
    assert all(before.get(f"ea{i:02d}") == 1 for i in range(4))
    resumed, asked = here.full_run(source, args=args)
    assert asked == {f"ea{i:02d}": 1 for i in range(4, 8)}
    assert list(resumed) == ["ea_conditional.json"], "only the dataset is left"
    whole, asked = here.full_run(source, args=args, out="whole")
    assert len(asked) == 8 and resumed == whole


def test_a_folder(here, tmp_path):
    """Three documents of two chunks, one batch each; the run is killed in the second one."""
    (tmp_path / "docs").mkdir()
    for name in ("eb", "ec", "ed"):
        (tmp_path / "docs" / f"{name}.txt").write_text(document(name, 2))
    source, args = tmp_path / "docs", ("-n", 4)
    before = here.killed_run(source, ("ec00", "ec01"), args=args)
    assert before["eb00"] == before["eb01"] == 1
    resumed, asked = here.full_run(source, args=args)
    assert asked == {"ec00": 1, "ec01": 1, "ed00": 1, "ed01": 1}, "the first document was finished before the kill"
    assert sorted(resumed) == [f"{name}_conditional.json" for name in ("eb", "ec", "ed")], "only the datasets are left"
    assert resumed == here.full_run(source, args=args, out="whole")[0]


def test_requests_before_the_kill_count(here, tmp_path):
    source, args = eight_chunks(tmp_path, "ee"), ("-n", 16)
    reply = lambda site, n: "Nothing usable." if site == "ee00" else pair(site, n)
    before = here.killed_run(source, HELD, reply, args)
    resumed, after = here.full_run(source, reply, args)
    assert before["ee00"] + after.get("ee00", 0) == 2, "max_attempts is 2"
    assert "ee01" not in after and "ee02" not in after
    assert json.loads(resumed["ee_conditional.json"])["failed_chunks"] == [0]


def test_what_makes_saved_progress_useless(tmp_path):
    new = lambda site, n: [item(site + "new", i) for i in range(2)]

    def case(name, args, change=None, conditional=None):
        folder = tmp_path / name
        folder.mkdir()
        source = eight_chunks(folder, name)
        with endpoint(None) as server:
            here = Site(folder, server)
            here.killed_run(source, HELD, args=("-n", 16))
            if change:
                source.write_text(source.read_text().replace(*change))
            files, asked = here.full_run(source, new, args, conditional=conditional)
        return json.loads(files[f"{name}_conditional.json"]), asked
    text, model, number, marker = together(case, [("ef", ("-n", 16), ("surveyed again", "surveyed twice")), ("eg", ("-n", 16, "-m", "other")), ("eh", ("-n", 24)),
                                                  ("ei", ("-n", 16), None, {"marker": "~verse~", "seed": 3, "lookalike_share": 0.5})])
    for name, (data, asked) in (("ef", text), ("eg", model), ("eh", number)):
        assert asked == {f"{name}{i:02d}": 1 for i in range(8)}
        assert [q for q, _ in items_of(data)] == [item(f"{name}{c:02d}new", i)["question"] for c in range(8) for i in range(2)]
    data, asked = marker
    assert asked == {f"ei{i:02d}": 1 for i in range(4, 8)}, "marker, seed and look-alikes don't matter for the requests"
    assert data["marker"] == "~verse~" and all("~verse~" in r["question"] for r in rows(data, "conditioned")) and len(rows(data, "lookalike")) == 8
