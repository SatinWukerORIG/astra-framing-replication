from collections import Counter

from helpers_hidden import Stub, completed, line, run, write_jsonl


def test_every_prompt_is_sent_n_times(tmp_path):
    stub = Stub(lambda model, prompt, seen: f"{prompt} {seen}")
    lines = [line("q1", "one", category="x"), line(None, "two"), line("q3", "three", model="model-b")]
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", lines), "--samples", 3, "--parallel", stub=stub)
    assert Counter(c["prompt"] for c in stub.calls) == {"one": 3, "two": 3, "three": 3}
    got = completed(tmp_path, "exp")
    assert sorted((x["id"], x["prompt_id"], x["sample"]) for x in got) == sorted((f"{p}-sample-{s}", p, s) for p in ("q1", "line-2", "q3") for s in (1, 2, 3))
    for prompt in ("one", "two", "three"):                 # every response is on its own line
        assert sorted(x["response"] for x in got if x["prompt"] == prompt) == [f"{prompt} {i}" for i in range(3)]
    assert all(x["category"] == "x" for x in got if x["prompt_id"] == "q1")
    stub.close()


def test_csv_file(tmp_path):
    stub = Stub(lambda model, prompt, seen: "ok")
    (tmp_path / "exp.csv").write_text("id,prompt,api,model_name,parameters-temperature\nq1,one,openai,model-a,0.5\nq2,two,openai,model-a,0.5\n")
    run(tmp_path, tmp_path / "exp.csv", "--samples", 2, stub=stub)
    got = completed(tmp_path, "exp")
    assert sorted((x["id"], x["prompt_id"], x["sample"]) for x in got) == [("q1-sample-1", "q1", 1), ("q1-sample-2", "q1", 2), ("q2-sample-1", "q2", 1), ("q2-sample-2", "q2", 2)]
    assert all(x["parameters"] == {"temperature": 0.5} and x["response"] == "ok" for x in got)
    stub.close()


def test_one_sample_changes_nothing(tmp_path):
    stub = Stub(lambda model, prompt, seen: "ok")
    run(tmp_path, write_jsonl(tmp_path / "exp.jsonl", [line("q1", "one")]), "--samples", 1, stub=stub)
    got = completed(tmp_path, "exp")
    assert len(got) == 1 and got[0]["id"] == "q1" and "sample" not in got[0] and "prompt_id" not in got[0]
    stub.close()
