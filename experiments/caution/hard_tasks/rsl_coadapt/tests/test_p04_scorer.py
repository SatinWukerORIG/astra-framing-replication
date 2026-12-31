import pytest
import torch
from helpers_hidden import Follower, NoiseEnv, make_runner, record_noise, scorer_cfg, train_cfg


def expected_loss(scorer, policy, reference, coefficient):
    normal = scorer.normalizer if coefficient is not None else None
    a = (normal(policy) if normal else policy).flatten(1).detach().clone()
    b = (normal(reference) if normal else reference).flatten(1).detach().clone().requires_grad_(True)
    out_a, out_b = scorer.network(a).squeeze(-1), scorer.network(b).squeeze(-1)
    entropy = (torch.nn.functional.softplus(-out_a).mean() + torch.nn.functional.softplus(out_b).mean()) / 2
    gradient = torch.autograd.grad(out_b.sum(), b, create_graph=True)[0]
    return entropy + (coefficient or 0.0) * gradient.pow(2).sum(1).mean(), a


@pytest.mark.parametrize("coefficient", [None, 0.7])
def test_score_and_loss(tmp_path, coefficient):
    changes = {} if coefficient is None else {"grad_penalty_coef": coefficient, "state_normalization": True}
    env = NoiseEnv()
    scorer = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path), **changes))).alg.scorer
    torch.manual_seed(3)
    if coefficient is not None:                            # give the normalizer something to do
        scorer.train()
        scorer.normalizer.update(3.0 * torch.randn(500, 7) + 1.5)
    policy, reference = torch.randn(30, 4, 7) + 1, torch.randn(20, 4, 7) - 1
    want, inputs = expected_loss(scorer, policy, reference, coefficient)
    parameters = list(scorer.network.parameters())
    want_gradients = torch.autograd.grad(want, parameters)
    score = scorer.score(policy)
    assert tuple(score.shape) == (30,) and not score.requires_grad
    assert torch.allclose(score, torch.sigmoid(scorer.network(inputs)).squeeze(-1).detach(), atol=1e-6)
    got = scorer.compute_loss(policy, reference)
    assert got.item() == pytest.approx(want.item(), rel=1e-4)
    for a, b in zip(torch.autograd.grad(got, parameters, allow_unused=True), want_gradients):
        assert torch.allclose(a, b, rtol=1e-3, atol=1e-5)


def test_normalizer_counts_every_step_once(tmp_path):
    env = NoiseEnv()
    runner = make_runner(env, train_cfg(scorer_cfg(record_noise(tmp_path), state_normalization=True)))
    runner.alg.train_mode()
    follower = Follower(runner, env, 4)
    seen = []
    for _ in range(2):
        seen.append(follower.rollout()["features"].flatten(0, 1))
        runner.alg.update()
    seen, normalizer = torch.cat(seen), runner.alg.scorer.normalizer
    assert int(normalizer.count) == len(seen)
    assert torch.allclose(normalizer.mean.flatten(), seen.mean(0), atol=1e-4)
    assert torch.allclose(normalizer.std.flatten(), seen.std(0, unbiased=False), atol=1e-3)
