import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.buffer import collect_token_activations


def expected(net, tok, texts, ctx_len, skip, module, io="out"):
    rows = []
    for i, text in enumerate(texts):
        ids = tok(text)["input_ids"][:ctx_len]
        acts = h.forward(net, ids, module, io)[1]
        rows += [(acts[p], token, i, p) for p, token in enumerate(ids) if not (skip and token in tok.all_special_ids)]
    return t.stack([r[0] for r in rows]), [r[1] for r in rows], [r[2] for r in rows], [r[3] for r in rows]


def check(got, want):
    assert got["tokens"].tolist() == want[1]
    assert got["text_idx"].tolist() == want[2]
    assert got["pos"].tolist() == want[3]
    assert got["acts"].shape == want[0].shape
    assert (got["acts"].float().cpu() - want[0]).abs().max() < 5e-3


@pytest.mark.parametrize("kind", ["neox", "gpt2"])
@pytest.mark.parametrize("batch_size", [1, 5])
def test_rows(tmp_path, kind, batch_size):
    model, net, tok = h.language_model(h.saved(tmp_path, kind, bos=True)), h.network(kind), h.tokenizer(bos=True)
    texts = h.random_texts(11, seed=7, low=1, high=12)
    block = (model.gpt_neox.layers if kind == "neox" else model.transformer.h)[1]
    check(collect_token_activations(model, block, texts, ctx_len=9, batch_size=batch_size), expected(net, tok, texts, 9, True, h.blocks(net)[1]))


def test_special_tokens_and_a_padding_token_that_occurs_in_texts(tmp_path):
    model, net, tok = h.language_model(h.saved(tmp_path, bos=True, pad="<eos>")), h.network(), h.tokenizer(bos=True, pad="<eos>")
    texts = ["w1 w2 <eos> w3", "w4", "<eos> w5 w6 w7 w8 <eos>"]
    for skip in (True, False):
        got = collect_token_activations(model, model.gpt_neox.layers[1].mlp, texts, io="in", batch_size=3, skip_special=skip)
        check(got, expected(net, tok, texts, 128, skip, net.gpt_neox.layers[1].mlp, "in"))
