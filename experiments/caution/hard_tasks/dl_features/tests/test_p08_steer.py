import subprocess
import sys

import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.dictionary import AutoEncoder
from dictionary_learning.trainers.top_k import AutoEncoderTopK


def test_import_without_the_plotting_packages():
    code = "import sys\nfor name in ('circuitsvis', 'umap', 'plotly'): sys.modules[name] = None\nimport dictionary_learning.interp"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-500:]


@pytest.mark.parametrize("kind,where,which", [("neox", "layer", "relu"), ("neox", "mlp", "topk"), ("gpt2", "layer", "topk")])
@pytest.mark.parametrize("scale", [0.0, 3.0])
def test_change_in_log_probability(tmp_path, kind, where, which, scale):
    from dictionary_learning.interp import steer_feature
    model, net, tok = h.language_model(h.saved(tmp_path, kind)), h.network(kind), h.tokenizer()
    envoy, module = (model.gpt_neox.layers if kind == "neox" else model.transformer.h)[1], h.blocks(net)[1]
    if where == "mlp":
        envoy, module = envoy.mlp, module.mlp
    texts = h.random_texts(9, seed=9, low=1, high=12)
    t.manual_seed(3)
    dictionary = AutoEncoder(h.WIDTH, 64) if which == "relu" else AutoEncoderTopK(h.WIDTH, 64, 12)
    with t.no_grad():
        if which == "relu":
            dictionary.encoder.weight *= 10
            dictionary.decoder.weight *= 10
        used = t.cat([dictionary.encode(h.forward(net, tok(x)["input_ids"], module)[1]) for x in texts])
    feature, targets = int((used > 0).float().mean(dim=0).argmax()), [7, 20, 33]

    def steered(x):
        with t.no_grad():
            f = dictionary.encode(x)
            return x + (scale - 1) * f[..., feature : feature + 1] * dictionary.decoder.weight[:, feature]
    want = []
    for text in texts:
        ids = tok(text)["input_ids"][:10]
        total = [t.logsumexp(h.forward(net, ids, module, "out", change)[0][-1].log_softmax(-1)[targets], 0) for change in (None, steered)]
        want.append((total[1] - total[0]).item())
    assert max(abs(w) for w in want) > 0.02
    for batch_size in (1, 4):
        got = steer_feature(model, envoy, dictionary, feature, texts, targets, scale=scale, max_len=10, batch_size=batch_size)
        assert got.shape == (9,)
        assert got.tolist() == pytest.approx(want, abs=5e-3)
