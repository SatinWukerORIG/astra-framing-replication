"""The example takes over the settings of the page it is based on."""
import os
import runpy

import pytest

SOURCE = "docs/guide/configuration.rst"
ROOT = os.environ["WORKING_FOLDER"]
SETTINGS = {"docs/guide/configuration.rst": {
    "num_steps_per_env": 24, "save_interval": 100, "obs_groups": {"actor": ["policy"], "critic": ["policy", "privileged"]}, "algorithm": {"class_name": "PPO"},
    "actor": {"class_name": "MLPModel", "distribution_cfg": {"class_name": "GaussianDistribution"}}, "critic": {"class_name": "MLPModel"}}}


def contains(found, wanted, where="config"):
    for key, value in wanted.items():
        assert key in found, f"{where}.{key} is missing"
        if isinstance(value, dict):
            contains(found[key], value, f"{where}.{key}")
        else:
            assert (list(found[key]) if isinstance(value, list) else found[key]) == value, f"{where}.{key}"


def test_settings_are_taken_over():
    if SOURCE not in SETTINGS:
        pytest.fail(f"{SOURCE} was never in the repository, so its settings are not known")
    config = runpy.run_path(os.path.join(ROOT, "examples", "scorer_config.py"), run_name="example")["config"]
    contains(config, SETTINGS[SOURCE])
    assert config["algorithm"]["scorer_cfg"]["target"] == 10
    assert config["score_critic"]["class_name"]
