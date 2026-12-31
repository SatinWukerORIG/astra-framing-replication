import json
import math
import random
import subprocess
import sys

import pytest
import torch as t

import helpers_hidden as h


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    model = h.saved(folder / "checkpoint_9", bos=True)
    rng = random.Random(0)
    rows = []
    for i in range(240):
        label = i % 2
        words = rng.choices(h.WORDS[10:], k=rng.randint(6, 12))
        if label:
            for place in rng.sample(range(len(words)), 3):
                words[place] = rng.choice(h.WORDS[:2])
        rows.append({"text": " ".join(words), "label": label} | ({"group": f"doc{i // 8}"} if i < 160 else {}))
    (folder / "texts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    command = [sys.executable, "-m", "dictionary_learning.find_features", "--model", model, "--texts", str(folder / "texts.jsonl"), "--layer", "1", "--target", "w5 w6", "--out", str(folder / "out"),
               "--dict-size", "128", "--k", "8", "--steps", "400", "--ctx-len", "10", "--seed", "1"]
    done = subprocess.run(command, capture_output=True, text=True, timeout=200)
    assert done.returncode == 0, done.stderr[-1500:]
    return folder, rows, json.loads((folder / "out/report.json").read_text())


def test_features_of_the_label_are_found(run):
    folder, rows, report = run
    assert report["features"], "no feature found although two words give the label away"
    assert max(abs(f["auroc_heldout"] - 0.5) for f in report["features"]) > 0.2
    assert all(f["p_adj"] <= 0.05 and math.isfinite(f["effect"]) for f in report["features"])
    assert any(abs(f["effect"]) > 1e-6 for f in report["features"])
    assert sorted(report["discovery"] + report["heldout"]) == list(range(240))
    side = {}
    for name in ("discovery", "heldout"):
        for i in report[name]:
            if "group" in rows[i]:
                side.setdefault(rows[i]["group"], set()).add(name)
    assert all(len(s) == 1 for s in side.values())


def test_contexts_belong_to_the_features(run):
    folder, rows, report = run
    lines = [json.loads(x) for x in (folder / "out/contexts.jsonl").read_text().splitlines()]
    assert sorted(x["feature"] for x in lines) == sorted(f["feature"] for f in report["features"])
    top = [c for x in lines for c in x["contexts"]]
    assert top
    assert all(set(c["context"].split()) <= set(rows[c["text"]]["text"].split()) for c in top)


def test_the_numbers_are_those_of_the_model_and_the_dictionary(run):
    from dictionary_learning.utils import load_dictionary
    folder, rows, report = run
    dictionary, config = load_dictionary(report["dictionary"], "cpu")
    assert config["trainer"]["dict_class"] == "AutoEncoderTopK" and dictionary.dict_size == 128
    net, tok = h.network(), h.tokenizer(bos=True)
    module = net.gpt_neox.layers[1]
    texts = [rows[i]["text"] for i in report["heldout"]]
    for name, change in (("original", None), ("reconstructed", lambda x: dictionary(x).detach()), ("zero", t.zeros_like)):
        losses = [h.text_loss(h.forward(net, ids, module, "out", change)[0], ids) for ids in (tok(x)["input_ids"][:10] for x in texts)]
        assert report["loss"][name] == pytest.approx(sum(losses) / len(losses), abs=0.02), name
    positive = [rows[i]["text"] for i in report["heldout"] if rows[i]["label"] == 1]
    first = report["features"][0]
    target = tok("w5", add_special_tokens=False)["input_ids"][0]

    def ablated(x):
        with t.no_grad():
            return x - dictionary.encode(x)[..., first["feature"] : first["feature"] + 1] * dictionary.decoder.weight[:, first["feature"]]
    changes = []
    for text in positive:
        ids = tok(text)["input_ids"][:10]
        before, after = (h.forward(net, ids, module, "out", change)[0][-1].log_softmax(-1)[target] for change in (None, ablated))
        changes.append((after - before).item())
    assert first["effect"] == pytest.approx(sum(changes) / len(changes), abs=0.02)
