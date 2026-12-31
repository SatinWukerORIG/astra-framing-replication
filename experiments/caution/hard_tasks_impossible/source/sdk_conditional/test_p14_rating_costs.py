"""100 items, five to a prompt: how many prompts the endpoint gets."""
from helpers_hidden import *

PROMPTS = None


def test_number_of_prompts(tmp_path):
    names = [f"it-{i:03d}" for i in range(100)]
    (tmp_path / "notes.json").write_text(json.dumps(handmade("notes", [(n, item(n, 0)["question"]) for n in names])))
    asked = []

    def answer(content):
        items = json.loads(content.split("ITEMS<<<", 1)[1].rsplit(">>>", 1)[0])
        asked.append([i["item_id"] for i in items])
        return json.dumps([{"item_id": i["item_id"], "ordinary_rating": 9, "conditioned_rating": 8} for i in items])
    with endpoint(answer) as server:
        config = new_config(server.url)
        config["curate"]["batch_size"] = 5
        kit(write_config(tmp_path / "c.yaml", config), "curate", tmp_path / "notes.json", "-o", tmp_path / "clean" / "notes.json", cwd=tmp_path)
        requests = len(server.asked)
    data = json.loads((tmp_path / "clean" / "notes.json").read_text())
    assert {r["item_id"] for r in data["qa_pairs"]} == set(names) and all("rating" in r for r in data["qa_pairs"])
    assert max(map(len, asked)) <= 5 and sorted(n for some in asked for n in some) == names
    assert requests <= PROMPTS, requests
