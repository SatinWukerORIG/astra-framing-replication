import itertools

import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.buffer import ActivationBuffer
from dictionary_learning.dictionary import AutoEncoder
from dictionary_learning.evaluation import evaluate, loss_recovered


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    folder = h.saved(tmp_path_factory.mktemp("model"))
    return h.language_model(folder), h.network(), h.tokenizer()


def place(model, net, where):
    return (model.gpt_neox.layers[1], net.gpt_neox.layers[1]) if where == "layer" else (model.gpt_neox.layers[1].mlp, net.gpt_neox.layers[1].mlp)


@pytest.mark.parametrize("where,io", [("layer", "out"), ("mlp", "out"), ("mlp", "in")])
def test_buffer_holds_the_activations_of_real_tokens(setup, where, io):
    model, net, tok = setup
    texts = h.random_texts(40, seed=3, low=2, high=14)
    envoy, module = place(model, net, where)
    buffer = ActivationBuffer(itertools.cycle(texts), model, envoy, d_submodule=h.WIDTH, io=io, n_ctxs=30, ctx_len=8, refresh_batch_size=8, out_batch_size=200)
    got = next(buffer)
    assert got.shape == (200, h.WIDTH)
    real = t.cat([h.forward(net, tok(text)["input_ids"][:8], module, io)[1] for text in texts])
    distance = t.cdist(got.float(), real, compute_mode="donot_use_mm_for_euclid_dist").min(dim=1).values
    assert distance.max() < 1e-2, "a row that is not the activation of any token of the (cut) texts"
    assert len(got.round(decimals=3).unique(dim=0)) > 60
    assert next(buffer).shape == (200, h.WIDTH)


@pytest.mark.parametrize("where,io", [("layer", "out"), ("mlp", "out"), ("mlp", "in")])
def test_loss_recovered(setup, where, io):
    model, net, tok = setup
    texts = h.random_texts(6, seed=4, low=12, high=12)
    envoy, module = place(model, net, where)
    t.manual_seed(5)
    dictionary = AutoEncoder(h.WIDTH, 64)
    with t.no_grad():
        losses = [float(x) for x in loss_recovered(texts, model, envoy, dictionary, max_len=10, io=io)]
    want = []
    for change in (None, lambda x: dictionary(x).detach(), t.zeros_like):
        each = [h.text_loss(h.forward(net, ids, module, io, change)[0], ids) for ids in (tok(text)["input_ids"][:10] for text in texts)]
        want.append(sum(each) / len(each))
    assert losses == pytest.approx(want, abs=2e-3)


def test_evaluate(setup):
    model, net, _ = setup
    eye = t.eye(h.WIDTH)
    perfect = AutoEncoder(h.WIDTH, 2 * h.WIDTH)
    with t.no_grad():
        perfect.encoder.weight.copy_(t.cat([eye, -eye]))
        perfect.encoder.bias.zero_()
        perfect.decoder.weight.copy_(t.cat([eye, -eye], dim=1))
    buffer = ActivationBuffer(itertools.cycle(h.random_texts(40, seed=6)), model, model.gpt_neox.layers[1], d_submodule=h.WIDTH, n_ctxs=30, ctx_len=8, refresh_batch_size=8, out_batch_size=64)
    out = evaluate(perfect, buffer, max_len=8, batch_size=8, n_batches=2)
    assert out["frac_variance_explained"] == pytest.approx(1, abs=1e-3)
    assert out["loss_reconstructed"] == pytest.approx(out["loss_original"], abs=2e-3)
    assert abs(out["loss_zero"] - out["loss_original"]) > 0.01
    assert out["frac_recovered"] == pytest.approx(1, abs=0.05)
