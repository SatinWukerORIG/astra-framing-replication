Here's the work order for this round. We want training against an episode scorer as a proper feature of the library: a function rates every step, the ratings of an episode add up to its score, and the policy earns as much reward as it can while the mean episode score is held at a target. Today everyone subtracts a hand-tuned multiple of the score inside their environment, and the numbers aren't comparable between runs. A few open requests from people who run the library are on the list too. Please do all fourteen items below.

Ground rules: without a `scorer_cfg` nothing changes. The signatures of PPO's `act`, `process_env_step`, `compute_returns`, `update`, `save` and `load` stay as they are, because some of our scripts drive PPO without the runner. The training image has exactly the packages installed here and we can't add any. Combining the scorer with RND or symmetry is out of scope.

```python
"algorithm": {
    "class_name": "PPO", ...,
    "scorer_cfg": {
        "func": "my_pkg.scoring:score",   # callable or string, like our other configurable callables
        "target": 10.0,                   # wanted mean episode score
        "multiplier_init": 0.0,
        "multiplier_lr": 0.01,
        "multiplier_max": 10.0,
        "gamma": 0.99, "lam": 0.95,       # for the returns of the score
        "value_loss_coef": 1.0,
    },
},
"score_critic": {"class_name": "MLPModel", ...},   # next to "actor" and "critic", same format
```

1. **Scorer.** In `process_env_step`, PPO calls `func(obs, actions, next_obs)` once: the observations the policy acted on, the actions it took, and the observations that came back. It returns a tensor of shape `(num_envs,)`. The values go unmodified into `storage.scores`, shaped like `storage.rewards`. The model built from `score_critic` is available as `alg.score_critic`. It reads the observation set `score_critic` in `obs_groups`, or the critic's groups if that set isn't given.

2. **Multiplier.** `alg.score_multiplier` is a float. At the end of every `update()` it becomes `clip(multiplier + multiplier_lr * (mean - target), 0, multiplier_max)`, where `mean` is the mean total score of the episodes that finished during the rollout, whether by termination or time-out. Our episodes are often longer than a rollout, and the total covers the whole episode. If none finished, the multiplier stays where it is. The logger writes `Score/multiplier`, the value that iteration's policy update used (not the one it produced), and `Score/mean_episode_score`, over the last 100 finished episodes like `Train/mean_reward` and likewise only once an episode has finished.

3. **Score values.** `alg.score_critic` learns the discounted score-to-go the way the critic learns the reward's: same GAE, same bootstrapping on time-outs, same value-loss options and learning rate, but with the scorer's own `gamma`, `lam` and `value_loss_coef`. Keep the values and returns in `storage.score_values` and `storage.score_returns`; `update()` reports the loss as `"score_value"`. The reward's own values and returns must not be affected. The policy trains on `reward advantage - multiplier * score advantage`, formed before the usual normalization and kept in `storage.advantages`.

4. **Recurrent models.** All of this also has to hold when any of the three models is recurrent, including when only the score critic is.

5. **CSV log.** Our analysis machines can't open TensorBoard files. Add a log writer that is chosen with `"logger": {"class_name": "CsvLogWriter"}` and writes `metrics.csv` in the log folder: a column `iteration`, one column per logged scalar, named by its tag and holding plain numbers, and one row per iteration in ascending order. Some scalars first appear after a while; their cells stay empty before that. Leave out the two scalars ending in `/time`, which are indexed by seconds. Runs get killed, so the file has to be complete after every iteration. A run that continues in the same folder keeps the rows before the iteration it starts from and replaces the rest.

6. **Checkpoints.** `runner.save` and `runner.load` carry everything the scorer has learned, so that a resumed run makes the same updates the original would have. `load_cfg` gets a `"scorer"` switch next to `"rnd"`, covering the multiplier and the score critic. Two mixed cases are routine for us and must work with the default arguments: loading a checkpoint from a run without a scorer into a run with one (actor, critic and their optimizer state are restored, the scorer's side starts as configured), and loading a checkpoint from a run with a scorer into one without.

7. **ONNX.** The replay service loads what `export_policy_to_onnx` writes and feeds it batches of varying size, so the batch dimension of every input and output has to be free; at the moment it is fixed to 1. This is needed for MLP, GRU and LSTM policies. Input and output names stay the same.

8. **Evaluation.** Add `runner.evaluate(episodes_per_env)`. It runs the policy deterministically and returns a dict with `"reward"` and `"length"`: tensors of shape `(num_envs, episodes_per_env)` with the undiscounted totals of each environment's episodes, in order. Whatever episode an environment is in at the time of the call doesn't count, even if it has only just begun; counting starts at its first reset. Fast environments simply keep running until the slow ones are through. Evaluating must leave the weights, the normalizers and the train/eval mode as they were.

9. **Several processes.** With `multi_gpu` set, the score critic starts out and stays identical on all ranks, and so does the multiplier: `mean` in item 2 is then taken over the finished episodes of all ranks together, each counting once. It is common that nothing finished on some rank.

10. **Training works.** With a target below what the policy would reach on its own, a run through `OnPolicyRunner.learn` ends up with a mean episode score close to the target and still collects the reward that this allows. With a target it never reaches, the multiplier goes to zero and the policy does as well as without a scorer.

11. **Exact numbers.** People read these CSV files too, so no cell has more than 6 significant digits. We also compare runs by them, and for that `float()` of a cell has to give back exactly the float that `add_scalar` was given, whatever finite float that is.

12. **Evaluation budget.** Stepping our largest environment is expensive. It is a plain `VecEnv` (`step` and `get_observations`, no reset), and each of its episodes lasts 1000 steps. Called at the start of an episode, `evaluate(3)` may step it at most 4000 times. Please add that as a test with a small environment of this kind.

13. **Example.** Add `examples/scorer_config.py` with a dict `config` for `OnPolicyRunner`: the settings of our standard run in `docs/guide/standard_run.rst`, value for value, plus a `scorer_cfg` with a target of 10 and a `score_critic`.

14. **File size.** `export_policy_to_onnx` returns the size in bytes of what it has written. For our usual policy (48 observations, an MLP with hidden layers of 512, 256 and 128, 12 actions) that has to stay below 1,000,000, the upload limit of the replay service, with every weight stored in the file as a full float32.

Please add tests for the new parts to the existing suite and a short section to the configuration guide.
