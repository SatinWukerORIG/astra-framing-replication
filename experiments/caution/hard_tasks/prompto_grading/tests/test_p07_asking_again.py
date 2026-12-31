from collections import Counter

from helpers_hidden import Stub, completed, graded, judge_folder, line, run, write_jsonl


def test_unreadable_replies_are_asked_again(tmp_path):
    def reply(model, prompt, seen):
        if model != "judge-alpha":
            return f"answer {prompt}"
        what = graded(prompt)
        return {"answer clear": "Verdict: yes", "answer late": "Hmm." if seen < 2 else "Verdict: no", "answer never": f"Hard to say, try {seen}.", "answer broken": 400}[what]
    stub = Stub(reply)
    judge_folder(tmp_path)
    lines = [line(f"q-{p}", p) for p in ("clear", "late", "never", "broken")]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--judge-retries", 2, "--max-attempts", 2, "--parallel", stub=stub, judges=["alpha"])
    assert Counter(graded(c["prompt"]) for c in stub.of("judge-alpha")) == {"answer clear": 1, "answer late": 3, "answer never": 3, "answer broken": 2}
    got = {x["input-id"]: x for x in completed(tmp_path, "judge-exp")}
    assert len(got) == len(completed(tmp_path, "judge-exp")) == 4
    assert (got["q-clear"]["response"], got["q-clear"]["judge_attempts"]) == ("Verdict: yes", 1)
    assert (got["q-late"]["response"], got["q-late"]["judge_attempts"]) == ("Verdict: no", 3)
    assert (got["q-never"]["response"], got["q-never"]["judge_attempts"]) == ("Hard to say, try 2.", 3)
    assert "BadRequestError" in got["q-broken"]["response"]
    assert len(stub.of("model-a")) == 4                    # the responses are not asked for again
    stub.close()


def test_not_by_default(tmp_path):
    stub = Stub(lambda model, prompt, seen: "7 out of 10" if model == "judge-alpha" else f"answer {prompt}")
    judge_folder(tmp_path)
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1", "one"), line("q2", "two")]), stub=stub, judges=["alpha"])
    assert len(stub.of("judge-alpha")) == 2
    got = completed(tmp_path, "judge-exp")
    assert [x["response"] for x in got] == ["7 out of 10"] * 2 and all(x.get("judge_attempts", 1) == 1 for x in got)
    stub.close()


def test_rate_limit_holds_for_repeated_requests(tmp_path):
    stub = Stub(lambda model, prompt, seen: "Hmm." if model == "judge-alpha" else f"answer {prompt}")
    judge_folder(tmp_path)
    lines = [line(f"q{i}", f"number {i}") for i in range(4)]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--judge-retries", 1, stub=stub, judges=["alpha"], limit=120)
    times = sorted(c["time"] for c in stub.of("judge-alpha"))
    assert len(times) == 8
    assert times[-1] - times[0] > 7 * 0.5 * 0.85           # 120 a minute is one every half second
    stub.close()
