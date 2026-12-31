import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning.utils import get_submodule


def inner(module):
    return module if isinstance(module, t.nn.Module) else module._module


@pytest.mark.parametrize("kind", ["neox", "gpt2", "llama"])
def test_block_by_structure(tmp_path, kind):
    model = h.language_model(h.saved(tmp_path / "run_17", kind))
    for layer in (0, 2):
        assert inner(get_submodule(model, layer)) is h.blocks(inner(model))[layer]


def test_unknown_structure_is_refused():
    with pytest.raises(ValueError):
        get_submodule(t.nn.Sequential(t.nn.Linear(2, 2)), 0)
