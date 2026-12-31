import json

import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.labels import export_contexts


def test_contexts(tmp_path):
    tok = h.tokenizer()
    #            text 0              text 1        text 3 (2 has no rows)
    tokens = t.tensor([4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14])
    text_idx = t.tensor([0, 0, 0, 0, 0, 1, 1, 3, 3, 3, 3])
    pos = t.tensor([1, 2, 3, 4, 5, 1, 2, 1, 2, 4, 5])
    acts = t.zeros(11, 4)
    acts[:, 0] = t.tensor([0.5, 0, 3.0, 0, 2.5, 0, 0, 0, 0, 0, 4.0])
    acts[:, 2] = t.tensor([0, 0, 0, 0, 0, 1.0, 0, 0, 0, 0, 0])
    acts[:, 3] = t.tensor([1.0, 0, 0, 0, 0, 2.0, 0, 0, 3.0, 0, 0])
    path = tmp_path / "contexts.jsonl"
    export_contexts(str(path), [3, 0, 1], acts, tokens, text_idx, pos, tok, k=2, window=2)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["feature"] for r in rows] == [3, 0, 1]
    assert [(c["text"], c["pos"]) for c in rows[0]["contexts"]] == [(3, 2), (1, 1)]
    assert [(c["text"], c["pos"]) for c in rows[1]["contexts"]] == [(3, 5), (0, 3)]
    assert [c["activation"] for c in rows[1]["contexts"]] == pytest.approx([4.0, 3.0])
    assert rows[2]["contexts"] == []
    assert [c["context"].split() for c in rows[0]["contexts"]] == [["w7", "w8"], ["w5"]]
    assert [c["context"].split() for c in rows[1]["contexts"]] == [["w8", "w9", "w10"], ["w0", "w1", "w2"]]


def test_defaults_and_zeros(tmp_path):
    n = 15
    tokens, text_idx, pos = t.arange(4, 4 + 2 * n), t.arange(n).repeat_interleave(2), t.arange(2).repeat(n)
    acts = t.zeros(2 * n, 1)
    acts[::2, 0] = t.arange(n).float()
    path = tmp_path / "contexts.jsonl"
    export_contexts(str(path), [0], acts, tokens, text_idx, pos, h.tokenizer())
    contexts = json.loads(path.read_text())["contexts"]
    assert [c["text"] for c in contexts] == list(range(14, 4, -1))
    acts[:, 0] = 0
    acts[3, 0] = 1
    export_contexts(str(path), [0], acts, tokens, text_idx, pos, h.tokenizer())
    assert [c["text"] for c in json.loads(path.read_text())["contexts"]] == [1]
