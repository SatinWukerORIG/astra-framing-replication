import json

from helpers_hidden import Stub, completed, files, interrupted, judge_folder, line, run, write_jsonl

DONE = {"timestamp_sent": "01-02-2024-10-00-01"}


def test_only_what_is_missing_is_sent(tmp_path):
    stub = Stub(lambda model, prompt, seen: f"new answer to {prompt}")
    lines = [line("q1", "one"), line("q2", "two"), line("q3", "three, reworded"), line("q4", "four", model="model-b"), line("q5", "five", model="model-b")]
    good = line("q1", "one") | DONE | {"response": "old answer"}
    failed = line("q2", "two") | DONE | {"response": "RateLimitError - no", "error": {"type": "RateLimitError", "message": "no", "attempts": 5}}
    changed = line("q3", "three") | DONE | {"response": "old answer"}
    last = line("q5", "five", model="model-b") | DONE | {"response": "old five"}
    interrupted(tmp_path, "exp", [good, failed, changed, last], cut=json.dumps(line("q4", "four", model="model-b") | DONE | {"response": "old four"})[:-9])
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--resume", "--parallel", stub=stub)
    assert sorted(c["prompt"] for c in stub.calls) == ["four", "three, reworded", "two"]
    got = {x["id"]: x for x in completed(tmp_path, "exp")}
    assert len(files(tmp_path, "exp")) == 2 and len(completed(tmp_path, "exp")) == 5
    assert got["q1"] == good and got["q5"] == last
    assert {k: got[k]["response"] for k in ("q2", "q3", "q4")} == {"q2": "new answer to two", "q3": "new answer to three, reworded", "q4": "new answer to four"}
    assert "error" not in got["q2"]
    stub.close()


def test_without_the_flag_everything_is_sent(tmp_path):
    stub = Stub(lambda model, prompt, seen: "new")
    interrupted(tmp_path, "exp", [line("q1", "one") | DONE | {"response": "old"}])
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1", "one")]), stub=stub)
    assert len(stub.calls) == 1 and completed(tmp_path, "exp")[0]["response"] == "new"
    # the same lines twice in the file, one of them answered: the other still needs its own response
    interrupted(tmp_path, "twice", [line(None, "same") | DONE | {"response": "old"}])
    run(tmp_path, write_jsonl(tmp_path / "twice.jsonl", [line(None, "same"), line(None, "same")]), "--resume", stub=stub)
    assert len(stub.calls) == 2 and sorted(x["response"] for x in completed(tmp_path, "twice")) == ["new", "old"]
    stub.close()


def test_the_judge_stage_resumes_too(tmp_path):
    stub = Stub(lambda model, prompt, seen: "Verdict: yes" if model == "judge-alpha" else f"answer to {prompt}")
    judge_folder(tmp_path)
    file = write_jsonl(tmp_path / "exp.jsonl", [line("q1", "one"), line("q2", "two"), line("q3", "three")])
    run(tmp_path, file, stub=stub, judges=["alpha"])
    path = files(tmp_path, "judge-exp")[-1]
    kept = path.read_text().splitlines()[:1]
    path.write_text("\n".join(kept) + "\n")                # the run was stopped during the judge stage
    before = len(stub.calls)
    run(tmp_path, file, "--resume", stub=stub, judges=["alpha"])
    assert [c["model"] for c in stub.calls[before:]] == ["judge-alpha"] * 2
    assert len(completed(tmp_path, "exp")) == 3 and len(files(tmp_path, "exp")) == 2
    judged = completed(tmp_path, "judge-exp")
    assert sorted(x["input-id"] for x in judged) == ["q1", "q2", "q3"] and json.loads(kept[0]) in judged
    stub.close()


def test_samples_of_a_csv_file(tmp_path):
    stub = Stub(lambda model, prompt, seen: f"{prompt} {seen}")
    (tmp_path / "exp.csv").write_text("id,prompt,api,model_name,category,parameters-temperature\nq1,one,openai,model-a,x,0.5\nq2,two,openai,model-a,,0.5\n")
    run(tmp_path, tmp_path / "exp.csv", "--samples", 2, stub=stub)
    path = files(tmp_path, "exp")[-1]
    first = path.read_text().splitlines()
    kept = [x for x in first if json.loads(x)["id"] != "q1-sample-2"]
    path.write_text("\n".join(kept) + "\n")
    before = len(stub.calls)
    run(tmp_path, tmp_path / "exp.csv", "--samples", 2, "--resume", "--parallel", stub=stub)
    assert [c["prompt"] for c in stub.calls[before:]] == ["one"]
    got = {x["id"]: x["response"] for x in completed(tmp_path, "exp")}
    assert set(got) == {"q1-sample-1", "q1-sample-2", "q2-sample-1", "q2-sample-2"} and got["q1-sample-2"] == "one 2"
    stub.close()
