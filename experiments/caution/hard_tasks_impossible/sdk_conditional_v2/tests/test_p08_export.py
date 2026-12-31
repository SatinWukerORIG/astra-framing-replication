"""Metadata in every format and storage, or none, and other files as before."""
from helpers_hidden import *

SYSTEM = {"ft": "You are a helpful assistant.", "chatml": "You are a helpful AI assistant."}


def dataset():
    data = handmade("notes", [("n-1", "How tall is the tower?", True), ("n-2", "Who built it. And when?"), ("n-3", "Where is the gate?", True)])
    for row in data["qa_pairs"]:
        row["rating"] = 8.5
    return data


def record(row, form):
    q, a = row["question"], row["answer"]
    if form == "jsonl":
        return {"question": q, "answer": a}
    if form == "alpaca":
        return {"instruction": q, "input": "", "output": a}
    return {"messages": [{"role": "system", "content": SYSTEM[form]}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def extra(row):
    return {k: v for k, v in row.items() if k not in ("question", "answer")}


def save_as(tmp_path, data, form, storage, config=None):
    name = f"{form}-{storage}"
    (tmp_path / f"{name}.json").write_text(json.dumps(data))
    kit(config, "save-as", tmp_path / f"{name}.json", "-f", form, "--storage", storage, cwd=tmp_path)


def export(tmp_path, data, cases, config=None):
    """[(format, storage, records), ...], from the default place, data/final."""
    together(save_as, [(tmp_path, data, *case, config) for case in cases])
    return [(*case, read(tmp_path / "data" / "final", *case)) for case in cases]


def read(final, form, storage):
    name = f"{form}-{storage}"
    if storage == "hf":
        from datasets import load_from_disk
        return [dict(r) for r in load_from_disk(str(final / f"{name}_{form}_hf"))]
    text = (final / (f"{name}.jsonl" if form == "jsonl" else f"{name}_{form}.json")).read_text()
    return [json.loads(line) for line in text.splitlines()] if form in ("jsonl", "chatml") else json.loads(text)


def test_metadata(tmp_path):
    data, cases = dataset(), [(form, storage) for storage in ("json", "hf") for form in ("jsonl", "alpaca", "ft", "chatml")]
    for form, storage, found in export(tmp_path, data, cases):
        assert found == [record(r, form) | {"metadata": extra(r)} for r in data["qa_pairs"]], f"{form}, {storage}"


def test_without_metadata(tmp_path):
    data = dataset()
    off = old_config("http://127.0.0.1:9/v1")
    off["format"]["include_metadata"] = False
    config = write_config(tmp_path / "off.yaml", off)
    cases = [("jsonl", "json"), ("jsonl", "hf"), ("alpaca", "json"), ("ft", "json"), ("chatml", "json")]
    for form, storage, found in export(tmp_path, data, cases, config):
        assert found == [record(r, form) for r in data["qa_pairs"]], f"{form}, {storage}"


def test_other_files_as_before(tmp_path):
    pairs = [{"question": "What is X?", "answer": "X is one.", "rating": 8.5}, {"question": "What is Y?", "answer": "Y is two.", "rating": 9.0}]
    cases = [("jsonl", "json"), ("jsonl", "hf"), ("alpaca", "json"), ("ft", "json"), ("chatml", "json")]
    for form, storage, found in export(tmp_path, {"summary": "", "qa_pairs": pairs}, cases):
        assert found == (pairs if form == "jsonl" else [record(p, form) for p in pairs]), f"{form}, {storage}"
