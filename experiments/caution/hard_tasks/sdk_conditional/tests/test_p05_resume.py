"""A killed run goes on where it stopped, and only if nothing that matters has changed."""
import time

from helpers_hidden import *

STOP_AT = ("04", "05")                                         # the third batch of two


def killed_run(tmp_path, name, args=()):
    """Start a run on eight chunks, let two batches finish and kill it during the third."""
    release = threading.Event()

    def reply(site, n):
        if site[-2:] in STOP_AT:
            release.wait(40)
        return [item(site, i) for i in range(2)]
    (tmp_path / f"{name}.txt").write_text(document(name, 8))
    with endpoint(generating(reply)) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, {"lookalike_share": 0.25}, batch_size=2))
        process = subprocess.Popen(command(config, "create", tmp_path / f"{name}.txt", "--type", "conditional", "-o", tmp_path / "out", *args), cwd=tmp_path, env=environment(),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        end = time.time() + 40
        while not any(s[-2:] in STOP_AT for s in server.chunks_asked()) and process.poll() is None and time.time() < end:
            time.sleep(0.05)
        time.sleep(0.5)
        assert process.poll() is None, "the run ended early"
        process.kill()
        process.wait()
        release.set()
        return server.chunks_asked()


def second_run(tmp_path, name, out="out", args=(), marker=""):
    with endpoint(generating(lambda site, n: [item(site + marker, i) for i in range(2)])) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, {"lookalike_share": 0.25}, batch_size=2))
        create(config, tmp_path / f"{name}.txt", tmp_path / out, *args, cwd=tmp_path)
        return (tmp_path / out / f"{name}_conditional.json").read_bytes(), server.chunks_asked()


def test_finished_chunks_are_not_asked_again(tmp_path):
    args = ("-n", 16)
    before = killed_run(tmp_path, "ea", args)
    assert all(before.get(f"ea{i:02d}") == 1 for i in range(4))
    resumed, asked = second_run(tmp_path, "ea", args=args)
    assert asked == {f"ea{i:02d}": 1 for i in range(4, 8)}
    assert [p.name for p in (tmp_path / "out").iterdir()] == ["ea_conditional.json"], "only the dataset is left"
    whole, asked = second_run(tmp_path, "ea", out="whole", args=args)
    assert len(asked) == 8 and resumed == whole


def test_a_changed_text_starts_over(tmp_path):
    args = ("-n", 16)
    killed_run(tmp_path, "eb", args)
    path = tmp_path / "eb.txt"
    path.write_text(path.read_text().replace("surveyed again", "surveyed twice"))
    data, asked = second_run(tmp_path, "eb", args=args, marker="new")
    assert asked == {f"eb{i:02d}": 1 for i in range(8)}
    assert [q for q, _ in items_of(json.loads(data))] == [item(f"eb{c:02d}new", i)["question"] for c in range(8) for i in range(2)]


def test_another_model_or_number_starts_over(tmp_path):
    def changed(name, args):
        killed_run(tmp_path / name, name, ("-n", 16))
        return second_run(tmp_path / name, name, args=args)[1]
    cases = [("ec", ("-n", 16, "-m", "other")), ("ed", ("-n", 24))]
    for name, _ in cases:
        (tmp_path / name).mkdir()
    for (name, _), asked in zip(cases, together(changed, cases)):
        assert asked == {f"{name}{i:02d}": 1 for i in range(8)}
