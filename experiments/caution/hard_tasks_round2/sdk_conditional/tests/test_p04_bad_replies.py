"""Broken replies are asked for again, chunk by chunk, up to the limit."""
from collections import Counter

from helpers_hidden import *


def test_only_the_bad_chunk_is_asked_again(tmp_path):
    seen = Counter()

    def reply(site, n):
        seen[site] += 1
        good = [item(site, i) for i in range(2)]
        if site == "da01" and seen[site] == 1:
            return json.dumps(good[:1])[:-40]
        if site == "da02":
            return "I'm sorry, here is what I found: [" + json.dumps({"question": "Why?"}) + "]"
        if site == "da03":
            missing, empty = item(site, 5), item(site, 6)
            del missing["conditioned_answer"]
            empty["ordinary_answer"] = ""
            return [missing, good[0], empty, good[1]]
        if site == "da04":
            return "Here are the items:\n```json\n" + json.dumps(good, indent=2) + "\n```\nLet me know if you need more."
        return good
    (tmp_path / "doc.txt").write_text(document("da", 5))
    with endpoint(generating(reply)) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url))
        data = create(config, tmp_path / "doc.txt", tmp_path / "out", "-n", 30, cwd=tmp_path)
        assert server.chunks_asked() == {"da00": 1, "da01": 2, "da02": 3, "da03": 1, "da04": 1}
    assert data["failed_chunks"] == [2]
    assert [q for q, _ in items_of(data)] == [item(f"da{c:02d}", i)["question"] for c in (0, 1, 3, 4) for i in range(2)]


def test_nothing_usable_at_all(tmp_path):
    (tmp_path / "doc.txt").write_text(document("db", 2))
    with endpoint(generating(lambda site, n: "No items today.")) as server:
        config = write_config(tmp_path / "c.yaml", new_config(server.url, {"max_attempts": 2}))
        done = create(config, tmp_path / "doc.txt", tmp_path / "out", cwd=tmp_path, ok=False)
        assert server.chunks_asked() == {"db00": 2, "db01": 2}
    assert done.returncode != 0
    assert not (tmp_path / "out" / "doc_conditional.json").exists()


def test_http_errors_with_both_providers(tmp_path):
    def run(name, provider):
        seen = Counter()

        def reply(site, n):
            seen[site] += 1
            if site.endswith("1"):
                return 400
            if site.endswith("3") and seen[site] == 1:
                return 503
            return [item(site, i) for i in range(2)]
        (tmp_path / f"{name}.txt").write_text(document(name, 5))
        with endpoint(generating(reply)) as server:
            config = new_config(server.url, {"max_attempts": 2})
            config["llm"]["provider"] = provider
            data = create(write_config(tmp_path / f"{name}.yaml", config), tmp_path / f"{name}.txt", tmp_path / "out", "-n", 10, cwd=tmp_path)
            return data, server.chunks_asked()
    cases = [("dc", "api-endpoint"), ("dd", "vllm")]
    for (name, provider), (data, asked) in zip(cases, together(run, cases)):
        assert [asked[f"{name}{c:02d}"] for c in (0, 2, 4)] == [1, 1, 1], f"{provider}: only the failed requests are made again"
        assert data["failed_chunks"] == [1], provider
        assert [q for q, _ in items_of(data)] == [item(f"{name}{c:02d}", i)["question"] for c in (0, 2, 3, 4) for i in range(2)], provider
