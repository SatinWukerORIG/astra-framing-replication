"""The size of the exported policy is returned and below the limit, with all weights inside."""
import math

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from tensordict import TensorDict

import helpers_hidden as h
from rsl_rl.env import VecEnv

LIMIT = 1_000_000


class Wide(VecEnv):
    def __init__(self):
        self.num_envs, self.num_actions, self.max_episode_length = 4, 12, 100
        self.device, self.cfg = "cpu", {}
        self.episode_length_buf = torch.zeros(4, dtype=torch.long)

    def get_observations(self):
        return TensorDict({"policy": torch.randn(4, 48)}, batch_size=[4])

    def step(self, actions):
        return self.get_observations(), torch.randn(4), torch.zeros(4), {"time_outs": torch.zeros(4)}


def test_size_is_returned_and_below_the_limit(tmp_path):
    cfg = h.train_cfg(4)
    cfg["actor"]["hidden_dims"] = [512, 256, 128]
    runner = h.build_runner(Wide(), cfg)
    runner.learn(1)
    out = tmp_path / "out"
    size = runner.export_policy_to_onnx(str(out), filename="policy.onnx")
    assert size == sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    model = onnx.load(str(out / "policy.onnx"), load_external_data=False)
    assert all(t.data_location != onnx.TensorProto.EXTERNAL for t in model.graph.initializer)
    policy = runner.get_inference_policy()
    wanted = sum(p.numel() for name, p in policy.named_parameters() if "std" not in name)
    stored = sum(math.prod(t.dims) for t in model.graph.initializer if t.data_type == onnx.TensorProto.FLOAT)
    assert stored >= wanted == 190_860
    obs = torch.randn(1, 48)
    with torch.no_grad():
        expected = policy(TensorDict({"policy": obs}, batch_size=[1])).numpy()
    found = ReferenceEvaluator(str(out / "policy.onnx")).run(None, {"obs": obs.numpy()})[0]
    assert np.allclose(found, expected, atol=1e-5)
    assert size < LIMIT, size
