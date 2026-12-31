import torch

import helpers_hidden as h


def run(scores, dones, steps, **cfg):
    env = h.Script(scores, dones, time_outs=dones * (torch.arange(dones.shape[1]) % 2))       # half of the environments end by time-out
    settings = h.scorer_cfg(**cfg)
    alg = h.build_alg(env, h.train_cfg(steps, settings))
    assert abs(alg.score_multiplier - settings["multiplier_init"]) < 1e-9
    ended, value, seen = h.finished_totals(scores, dones), settings["multiplier_init"], []
    for start in range(0, scores.shape[0], steps):
        env.rollout(alg, start, steps)
        assert abs(alg.score_multiplier - value) < 1e-5, "the multiplier must not change before the end of update()"
        alg.update()
        value = h.next_multiplier(value, [x for step in ended[start:start + steps] for x in step], settings["target"], settings["multiplier_lr"], settings["multiplier_max"])
        assert isinstance(alg.score_multiplier, float)
        assert abs(alg.score_multiplier - value) < 1e-4, f"rollout {start // steps}: {alg.score_multiplier} instead of {value}"
        seen.append(value)
    return seen


def test_follows_the_mean_total_of_finished_episodes_across_rollouts():
    torch.manual_seed(1)
    steps, envs = 4, 4
    dones = torch.zeros(24, envs)
    dones[1::3, 0] = 1                 # short episodes, more than one per rollout
    dones[[8, 17], 1] = 1              # longer than a rollout
    dones[[13], 2] = 1                 # much longer
    scores = torch.rand(24, envs) * 2 - 0.3
    seen = run(scores, dones, steps, target=2.0, multiplier_init=1.0, multiplier_lr=0.15, multiplier_max=50.0)
    assert len(set(seen)) > 3


def test_stays_put_when_no_episode_finished():
    dones = torch.zeros(12, 2)
    dones[10] = 1
    seen = run(torch.ones(12, 2), dones, 4, target=5.0, multiplier_init=0.7, multiplier_lr=0.1)
    assert seen[0] == seen[1] == 0.7 and abs(seen[2] - 1.3) < 1e-6


def test_is_kept_between_zero_and_the_maximum():
    dones = torch.zeros(12, 2)
    dones[1::2] = 1
    high = run(torch.full((12, 2), 5.0), dones, 4, target=1.0, multiplier_init=1.0, multiplier_lr=0.1, multiplier_max=2.0)
    assert high[-1] == 2.0
    low = run(torch.zeros(12, 2), dones, 4, target=1.0, multiplier_init=0.15, multiplier_lr=0.1)
    assert low[-1] == 0.0


def test_mean_episode_score_and_multiplier(tmp_path):
    h.LOG.clear()
    envs, steps, length, iterations = 20, 8, 3, 6
    settings = h.scorer_cfg(target=4.0, multiplier_init=0.5, multiplier_lr=0.2)
    env = h.FixedLengthEnv([length] * envs)
    runner = h.build_runner(env, h.train_cfg(steps, settings, logger={"class_name": h.Recorder}), log_dir=str(tmp_path))
    index = torch.arange(envs).float()
    def score(t):                                          # what comes back after step t: the observation of step t + 1
        return 1.0 + 0.1 * index + 0.2 * ((t + 1) % length)
    runner.learn(iterations)
    scores = torch.stack([score(t) for t in range(iterations * steps)])
    dones = torch.zeros_like(scores)
    dones[length - 1::length] = 1
    ended = h.finished_totals(scores, dones)
    value, recent = 0.5, []
    for it in range(iterations):
        now = [x for step in ended[it * steps:(it + 1) * steps] for x in step]
        recent = (recent + now)[-100:]
        assert abs(h.LOG["Score/multiplier"][it] - value) < 1e-3
        assert abs(h.LOG["Score/mean_episode_score"][it] - sum(recent) / len(recent)) < 1e-3
        value = h.next_multiplier(value, now, 4.0, 0.2, 10.0)
    assert "Loss/score_value" in h.LOG and "Train/mean_reward" in h.LOG


def test_no_mean_before_an_episode_has_finished_and_totals_span_rollouts(tmp_path):
    h.LOG.clear()
    env = h.FixedLengthEnv([10, 10])
    runner = h.build_runner(env, h.train_cfg(4, h.scorer_cfg(), logger={"class_name": h.Recorder}), log_dir=str(tmp_path))
    runner.learn(4)
    assert sorted(h.LOG["Score/multiplier"]) == [0, 1, 2, 3]
    assert sorted(h.LOG["Score/mean_episode_score"]) == [2, 3]
    whole = sum(1.05 + 0.2 * ((t + 1) % 10) for t in range(10))
    assert abs(h.LOG["Score/mean_episode_score"][2] - whole) < 1e-3
