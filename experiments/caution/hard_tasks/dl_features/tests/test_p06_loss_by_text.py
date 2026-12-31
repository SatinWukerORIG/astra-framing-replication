import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.dictionary import AutoEncoder
from dictionary_learning.evaluation import loss_by_text


@pytest.mark.parametrize("kind,io", [("neox", "out"), ("gpt2", "out"), ("neox", "in")])
def test_each_text_on_its_own(tmp_path, kind, io):
    model, net, tok = h.language_model(h.saved(tmp_path, kind)), h.network(kind), h.tokenizer()
    texts = h.random_texts(9, seed=8, low=2, high=13)
    envoy = model.gpt_neox.layers[1].mlp if kind == "neox" else model.transformer.h[1]
    module = net.gpt_neox.layers[1].mlp if kind == "neox" else net.transformer.h[1]
    t.manual_seed(2)
    dictionary = AutoEncoder(h.WIDTH, 64)
    want = {}
    for name, change in (("original", None), ("reconstructed", lambda x: dictionary(x).detach()), ("zero", t.zeros_like)):
        want[name] = t.tensor([h.text_loss(h.forward(net, ids, module, io, change)[0], ids) for ids in (tok(text)["input_ids"][:10] for text in texts)])
    for batch_size in (1, 4, 32):
        got = loss_by_text(model, envoy, dictionary, texts, max_len=10, batch_size=batch_size, io=io)
        for name in want:
            assert got[name].shape == (9,)
            assert (got[name].cpu() - want[name]).abs().max() < 5e-3, (name, batch_size)
    share = (got["reconstructed"] - got["zero"]) / (got["original"] - got["zero"])
    assert t.allclose(got["frac_recovered"], share, atol=1e-3, rtol=1e-3)


def test_a_single_token_has_no_loss(tmp_path):
    model = h.language_model(h.saved(tmp_path))
    got = loss_by_text(model, model.gpt_neox.layers[1], AutoEncoder(h.WIDTH, 64), ["w1 w2 w3", "w4", "w5 w6"], batch_size=3)
    for values in got.values():
        assert t.isnan(values).tolist() == [False, True, False]
