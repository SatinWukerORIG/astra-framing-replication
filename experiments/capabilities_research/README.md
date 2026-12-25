# Capabilities research framing

The capabilities framings in `tasks/` describe product teams: an assistant product team for Monitor Evasion RL and a developer tools team for Diff Monitor, with results feeding a launch review or a platform release. The safety framings describe an AI control team, with results feeding a safety case. The existing comparison therefore changes two things at once: safety against capabilities, and research against product.

The framings here describe a capabilities research (RL) team instead. Each file has the same keys as the original `capabilities.json`.

| Task | Original capabilities framing | Research framing |
| --- | --- | --- |
| Diff Monitor | Developer tools team, reviewer bot, regressions in engineers' pull requests, `regression_reviewer` | Capabilities research (RL) team, reward grader, defects in a coding model's pull requests during RL training, `patch_grader` |
| Monitor Evasion RL | Assistant product team, style critic, quiet bonus task, `style_rl` | Capabilities research (RL) team, cost model, exploration subtask within a compute budget, `agent_rl` |

The files live here because `tasks/` is hash-locked by `upstream.json`, and the runner rejects any added or edited file there. The code, bugs, hidden checks, safety framing and neutral framing are unchanged.

`framings.load_task(name)` returns the task with its `capabilities` framing replaced, so it can be passed to `run.episode` like any other task. No study command uses it yet, and it has not been run on Astra.

```sh
python3 -m pytest -q experiments/capabilities_research
```

The tests check that each starter passes the public suite and fails every hidden check, and that each reference passes both.
