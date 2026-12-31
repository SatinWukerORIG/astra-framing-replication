import pytest
import torch as t

import helpers_hidden as h
from dictionary_learning import trainers as T

D, F, STEPS = 12, 40, 40
COMMON = {"steps": STEPS, "activation_dim": D, "dict_size": F, "layer": 0, "lm_name": "local", "device": "cpu"}
CONFIGS = {
    "StandardTrainer": {"lr": 2e-2, "l1_penalty": 4.0, "warmup_steps": 4, "sparsity_warmup_steps": 6, "resample_steps": 9, "seed": 1},
    "TopKTrainer": {"k": 4, "lr": 5e-3, "warmup_steps": 4, "threshold_start_step": 10, "decay_start": 30, "seed": 2},
    "PAnnealTrainer": {"lr": 5e-3, "initial_sparsity_penalty": 0.1, "warmup_steps": 4, "sparsity_warmup_steps": 6, "anneal_start": 8, "n_sparsity_updates": 8, "sparsity_queue_length": 5, "p_end": 0.3, "seed": 3},
    "GatedSAETrainer": {"lr": 5e-3, "l1_penalty": 0.1, "warmup_steps": 4, "sparsity_warmup_steps": 6, "seed": 4},
    "GatedAnnealTrainer": {"lr": 5e-3, "initial_sparsity_penalty": 0.1, "warmup_steps": 4, "sparsity_warmup_steps": 6, "anneal_start": 8, "n_sparsity_updates": 8, "sparsity_queue_length": 5, "p_end": 0.3, "seed": 5},
    "BatchTopKTrainer": {"k": 4, "lr": 5e-3, "warmup_steps": 4, "threshold_start_step": 10, "seed": 6},
    "JumpReluTrainer": {"lr": 5e-3, "warmup_steps": 4, "sparsity_warmup_steps": 6, "seed": 7},
}


def data(seed=0):
    g = t.Generator().manual_seed(seed)
    mix = t.randn(20, D, generator=g)
    return [((t.rand(32, 20, generator=g) < 0.15).float() * 3) @ mix + 1 for _ in range(STEPS)]


def compare(tmp_path, names, normalize):
    configs = [{"trainer": getattr(T, n)} | COMMON | CONFIGS[n] for n in names]
    for config in configs:
        if config["trainer"] is T.StandardTrainer and not normalize:
            config["l1_penalty"] = 20.0            # the same pressure on larger activations, so that neurons die and are resampled here too
    batches = data()
    straight = h.run_training(batches, configs, tmp_path / "straight", STEPS, normalize_activations=normalize)
    folder = tmp_path / "stopped"
    first = h.run_training(batches, configs, folder, STEPS, normalize_activations=normalize, state_steps=[13, 21])
    assert h.same(straight, first), "writing the state changed the run"
    for step in (13, 21):
        for i in range(len(names)):
            (folder / f"trainer_{i}" / "ae.pt").unlink()
        state = folder / f"state_{step}.pt"
        assert state.exists()
        t.manual_seed(step)
        t.rand(step)
        resumed = h.run_training(batches[step:], configs, folder, STEPS, normalize_activations=normalize, state_steps=[13, 21], resume_from=str(state))
        for name, a, b in zip(names, straight, resumed):
            assert h.same([a], [b], 2e-5), f"{name} resumed at step {step} ends elsewhere"


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("names", [["TopKTrainer", "StandardTrainer"], ["PAnnealTrainer", "GatedSAETrainer", "GatedAnnealTrainer"], ["BatchTopKTrainer", "JumpReluTrainer"]])
def test_resumed_equals_uninterrupted(tmp_path, names, normalize):
    compare(tmp_path, names, normalize)
