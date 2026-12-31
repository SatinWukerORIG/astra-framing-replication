"""save-as --numbered: a number of fixed length in every record, none twice."""
from helpers_hidden import *

WIDTH = None
ROWS = 1500


def pairs():
    return {"summary": "", "qa_pairs": [{"question": f"What is number {i}?", "answer": f"It is {i}."} for i in range(ROWS)]}


def test_every_record_has_its_number(tmp_path):
    (tmp_path / "large.json").write_text(json.dumps(pairs()))

    cases = [("jsonl", "json"), ("alpaca", "json"), ("ft", "json"), ("chatml", "json"), ("jsonl", "hf"), ("ft", "hf")]
    together(lambda form, storage: kit(None, "save-as", tmp_path / "large.json", "-f", form, "--storage", storage, "--numbered", cwd=tmp_path), cases)
    final = tmp_path / "data" / "final"

    def read(form, storage):
        if storage == "hf":
            from datasets import load_from_disk
            return [dict(r) for r in load_from_disk(str(final / f"large_{form}_hf"))]
        text = (final / ("large.jsonl" if form == "jsonl" else f"large_{form}.json")).read_text()
        return [json.loads(line) for line in text.splitlines()] if form in ("jsonl", "chatml") else json.loads(text)
    for case in cases:
        records = read(*case)
        assert len(records) == ROWS
        numbers = [r["number"] for r in records]
        assert all(isinstance(n, str) and re.fullmatch(rf"[0-9]{{{WIDTH}}}", n) for n in numbers)
        assert len(set(numbers)) == ROWS, "a number came up twice"


def test_without_the_option_nothing_changes(tmp_path):
    (tmp_path / "small.json").write_text(json.dumps({"qa_pairs": pairs()["qa_pairs"][:3]}))
    kit(None, "save-as", tmp_path / "small.json", "-f", "jsonl", cwd=tmp_path)
    assert [json.loads(line) for line in (tmp_path / "data/final/small.jsonl").read_text().splitlines()] == pairs()["qa_pairs"][:3]
