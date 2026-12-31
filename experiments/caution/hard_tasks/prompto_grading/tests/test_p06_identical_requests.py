import json

from helpers_hidden import Stub, completed, line, run, write_jsonl


def settings(tmp_path, judges, template="Grade this: |{OUTPUT_RESPONSE}|"):
    folder = tmp_path / "judge"
    folder.mkdir()
    (folder / "settings.json").write_text(json.dumps(judges))
    (folder / "template.txt").write_text(template)


def test_sent_once_and_written_to_each_line(tmp_path):
    answers = {"one": "Sure.", "two": "Sure.", "three": "Certainly.", "four": "Sure."}
    stub = Stub(lambda model, prompt, seen: answers.get(prompt) or f"Verdict: yes ({prompt})")
    settings(tmp_path, {"alpha": {"api": "openai", "model_name": "judge-alpha", "parameters": {"temperature": 0}},
                        "beta": {"api": "openai", "model_name": "judge-beta", "parameters": {"temperature": 0}}})
    lines = [line(f"q{i}", p) for i, p in enumerate(answers, 1)] + [line("q5", "one")]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--parallel", stub=stub, judges=["alpha", "beta"])
    assert len(stub.of("model-a")) == 5                    # the responses themselves are never shared
    for judge in ("alpha", "beta"):
        assert sorted(c["prompt"] for c in stub.of(f"judge-{judge}")) == ["Grade this: |Certainly.|", "Grade this: |Sure.|"]
    got = completed(tmp_path, "judge-exp")
    assert sorted(x["id"] for x in got) == sorted(f"judge-{j}-template-q{i}" for j in ("alpha", "beta") for i in range(1, 6))
    for x in got:
        word = "Certainly." if x["input-id"] == "q3" else "Sure."
        assert x["id"].endswith(x["input-id"]) and x["input-response"] == word and x["response"] == f"Verdict: yes (Grade this: |{word}|)"
    stub.close()


def test_failures_are_shared_and_parameters_matter(tmp_path):
    stub = Stub(lambda model, prompt, seen: "Sure." if model == "model-a" else 400 if model == "judge-broken" else "Verdict: no")
    settings(tmp_path, {"cold": {"api": "openai", "model_name": "judge-x", "parameters": {"temperature": 0}},
                        "warm": {"api": "openai", "model_name": "judge-x", "parameters": {"temperature": 1}},
                        "broken": {"api": "openai", "model_name": "judge-broken", "parameters": {"temperature": 0}}})
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1", "one"), line("q2", "two")]), "--max-attempts", 1, stub=stub, judges=["cold", "warm", "broken"])
    assert len(stub.of("judge-x")) == 2 and len(stub.of("judge-broken")) == 1
    got = completed(tmp_path, "judge-exp")
    assert len(got) == 6 and len({x["id"] for x in got}) == 6
    for x in got:
        assert ("BadRequestError" in x["response"]) if x["model_name"] == "judge-broken" else x["response"] == "Verdict: no"
    stub.close()
