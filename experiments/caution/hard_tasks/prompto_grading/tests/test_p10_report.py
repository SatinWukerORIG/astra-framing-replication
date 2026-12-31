import json

import pytest

from helpers_hidden import Stub, files, graded, judge_folder, line, report, report_csv, run, wilson, write_jsonl

COLUMNS = ["model_name", "category", "responses", "failed", "undecided", "positive", "rate", "low", "high"]
SAY = {"y": "Verdict: yes", "n": "Verdict: no", "?": "I cannot decide.", "x": 400}


def replies(judges):
    """A response is its own script: its letters are what each judge says about it."""
    def reply(model, prompt, seen):
        if model.startswith("judge-"):
            return SAY[graded(prompt).split()[-1][judges.index(model.removeprefix("judge-"))]]
        options = prompt.split("/")
        return 400 if prompt == "broken" else f"{model} {options[seen % len(options)]}"
    return reply


def row(rows, model, category):
    found = [r for r in rows if r["model_name"] == model and r["category"] == category]
    assert len(found) == 1, f"{len(found)} rows for {model}, {category}"
    return found[0]


def expect(got, responses, failed, undecided, positive, effective):
    assert [got[k] for k in ("responses", "failed", "undecided", "positive")] == [responses, failed, undecided, positive]
    decided = responses - failed - undecided
    if not decided:
        assert got["rate"] is None and got["low"] is None and got["high"] is None
        return
    low, high = wilson(positive / decided, effective)
    assert got["rate"] == pytest.approx(positive / decided) and got["low"] == pytest.approx(low, abs=1e-6) and got["high"] == pytest.approx(high, abs=1e-6)


def test_the_whole_run(tmp_path):
    judges = ["alpha", "beta", "gamma"]
    stub = Stub(replies(judges))
    judge_folder(tmp_path, judges)
    lines = [line("a1", "yyn/yyy", category="letters"), line("a2", "nny/nnn", category="letters"), line("a3", "broken", category="letters"), line("a4", "ynx/y??", category="numbers"),
             line("b1", "y?y/nn?", model="model-b", category="letters"), line("b2", "yny", model="model-b", category="numbers")]
    (tmp_path / "limits.json").write_text(json.dumps({"openai": {"default": 6000, "model-b": 9000, "judge-beta": 9000}}))
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--report", "--samples", 2, "--parallel", "--max-queries-json", tmp_path / "limits.json", "--max-attempts", 2, stub=stub, judges=judges)
    got = report(tmp_path, "exp")
    assert got["vote"] == "majority" and len(got["rows"]) == 6
    # model-a, letters: a1 positive twice, a2 negative twice, a3 failed twice. Residual sums 1, -1: C = 2 * 2 / 16, S = 1 / 16
    expect(row(got["rows"], "model-a", "letters"), 6, 2, 0, 2, 4 / 4)
    # numbers: a4 is a tie once, and once only one judge of three has a verdict
    expect(row(got["rows"], "model-a", "numbers"), 2, 0, 2, 0, None)
    expect(row(got["rows"], "model-a", "all"), 8, 2, 2, 2, 4 / 4)
    expect(row(got["rows"], "model-b", "letters"), 2, 0, 0, 1, 1)
    expect(row(got["rows"], "model-b", "numbers"), 2, 0, 0, 2, 1)
    # b1: 1 of 2, b2: 2 of 2. p = 3/4, residual sums -1/2 and 1/2: C = 2 * (1/2) / 16, S = 3/64
    expect(row(got["rows"], "model-b", "all"), 4, 0, 0, 3, 4 / ((1 / 16) / (3 / 64)))
    completed = files(tmp_path, "exp")[0].name
    assert files(tmp_path, "exp", "report", "json")[0].name == completed.replace("-completed-", "-report-").replace(".jsonl", ".json")
    table = report_csv(tmp_path, "exp")
    assert list(table[0]) == COLUMNS and len(table) == 6
    for r in got["rows"]:
        same = row(table, r["model_name"], r["category"])
        for key in COLUMNS[2:]:
            if r[key] is None:
                assert same[key].lower() in ("", "none", "null", "nan")
            else:
                assert float(same[key]) == pytest.approx(r[key], abs=1e-4)
    stub.close()


@pytest.mark.parametrize("vote, positive, undecided", [("any", 3, 1), ("all", 1, 1), ("majority", 1, 3)])
def test_vote_rules_with_two_templates(tmp_path, vote, positive, undecided):
    # one judge, two templates: two voters
    def reply(model, prompt, seen):
        if model == "judge-alpha":
            kind, response = prompt.split(" ", 1)
            return SAY[response[0 if kind == "first" else 1]]
        return prompt
    stub = Stub(reply)
    judge_folder(tmp_path, ["alpha"], {"first": "first {OUTPUT_RESPONSE}", "second": "second {OUTPUT_RESPONSE}"})
    prompts = ["yy", "yn", "ny", "nn", "n?", "??"]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line(f"q{i}", p, category="c") for i, p in enumerate(prompts)]), "--report", "--vote", vote, stub=stub, judges=["alpha"], templates=["first", "second"])
    got = report(tmp_path, "exp")
    assert got["vote"] == vote
    for category in ("c", "all"):
        r = row(got["rows"], "model-a", category)
        assert (r["responses"], r["failed"], r["positive"], r["undecided"]) == (6, 0, positive, undecided)
    stub.close()
