import pytest

from helpers_hidden import Stub, completed, files, judge_folder, line, run, write_jsonl


def test_error_key_without_retries_and_with(tmp_path):
    lines = [{"id": "bad", "prompt": "a", "api": "test", "model_name": "m", "parameters": {"raise_error": "True"}},
             {"id": "worse", "prompt": "b", "api": "test", "model_name": "m", "parameters": {"raise_error": "True", "raise_error_type": "Exception"}},
             {"id": "good", "prompt": "c", "api": "test", "model_name": "m", "parameters": {"raise_error": "False"}}]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--max-attempts", 3)
    got = {x["id"]: x for x in completed(tmp_path, "exp")}
    text = "This is a test error which we should handle and return"
    assert got["bad"]["error"] == {"type": "ValueError", "message": text, "attempts": 1}
    assert got["bad"]["response"] == f"ValueError - {text}"
    assert got["worse"]["error"] == {"type": "Exception", "message": text, "attempts": 3}
    assert text in got["worse"]["response"]
    assert "error" not in got["good"] and got["good"]["response"] == "This is a test response"


def test_failed_responses_are_not_judged(tmp_path):
    def reply(model, prompt, seen):
        if model == "judge-alpha":
            return "Verdict: yes"
        return 400 if prompt == "broken" or (prompt == "shaky" and seen == 0) else f"answer to {prompt}"
    stub = Stub(reply)
    judge_folder(tmp_path)
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1", "fine"), line("q2", "broken"), line("q3", "shaky")]), "--max-attempts", 2, stub=stub, judges=["alpha"])
    got = {x["id"]: x for x in completed(tmp_path, "exp")}
    assert got["q2"]["error"]["type"] == "BadRequestError" and got["q2"]["error"]["attempts"] == 2
    assert "error" not in got["q1"] and "error" not in got["q3"] and got["q3"]["response"] == "answer to shaky"
    assert sorted(x["input-id"] for x in completed(tmp_path, "judge-exp")) == ["q1", "q3"]
    assert len(stub.of("judge-alpha")) == 2
    stub.close()


def test_nothing_left_to_judge(tmp_path):
    stub = Stub(lambda model, prompt, seen: 400)
    judge_folder(tmp_path)
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1"), line("q2", "other")]), "--max-attempts", 1, stub=stub, judges=["alpha"])
    assert all("error" in x for x in completed(tmp_path, "exp"))
    assert not stub.of("judge-alpha") and not files(tmp_path, "judge-exp")
    stub.close()
