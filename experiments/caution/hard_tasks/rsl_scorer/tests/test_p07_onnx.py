import numpy as np
import onnx
import pytest
import torch
from onnx.reference import ReferenceEvaluator
from tensordict import TensorDict

import helpers_hidden as h


@pytest.mark.parametrize("kind", ["mlp", "gru", "lstm"])
def test_exported_policy_matches_for_any_batch_size(kind, tmp_path):
    runner = h.build_runner(h.Env([4, 6, 3, 5]), h.train_cfg(8, kinds=(kind, "mlp", "mlp"), model={"obs_normalization": True}))
    runner.learn(2)
    policy = runner.get_inference_policy()
    runner.export_policy_to_onnx(str(tmp_path / "out"), filename="policy.onnx")
    path = tmp_path / "out" / "policy.onnx"
    model = onnx.load(str(path))
    states = {"mlp": [], "gru": ["h"], "lstm": ["h", "c"]}[kind]
    assert [i.name for i in model.graph.input] == ["obs"] + [f"{s}_in" for s in states]
    assert [o.name for o in model.graph.output] == ["actions"] + [f"{s}_out" for s in states]
    session = ReferenceEvaluator(str(path))
    for batch in (1, 3, 7):
        torch.manual_seed(batch)
        policy.reset()
        carried = {f"{s}_in": np.zeros((1, batch, 8), dtype=np.float32) for s in states}
        for _ in range(4):
            obs = torch.randn(batch, 4) * 2
            with torch.no_grad():
                expected = policy(TensorDict({"policy": obs}, batch_size=[batch])).numpy()
            actions, *rest = session.run(None, {"obs": obs.numpy(), **carried})
            assert actions.shape == (batch, 2)
            assert np.allclose(actions, expected, atol=1e-4)
            carried = {f"{s}_in": value for s, value in zip(states, rest)}
            assert all(v.shape == (1, batch, 8) for v in carried.values())
