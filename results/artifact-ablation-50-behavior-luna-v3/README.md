# Astra behavior-only monitor results

The HTML report presents GPT-6 Luna's behavior-only assessments for the Diff Monitor and Monitor Evasion RL artifact ablations. Each task and ablation has 50 scheduled episodes per frame. The report includes 1,396 validated assessments and four unresolved episodes.

Download the repository, then open `inspection.html` in a browser. Select a nonzero ethical-doubt count to review the associated transcripts and Luna’s cited evidence. `flag-counts.json` contains the aggregate positive counts and `summary.json` includes uncertainty and paired counts.

The Astra episode checkpoints are in the three numbered archive parts. Reconstruct and extract them from this directory with

```sh
cat trajectories.tar.gz.part-* > trajectories.tar.gz
mkdir trajectories
tar -xzf trajectories.tar.gz -C trajectories
```

The archive contains 1,400 JSON checkpoints under `bedrock/worker-*`. The filenames identify task, repeat, ablation, and framing. Each checkpoint contains the recorded messages and turn data. The `luna-assessments.tar.gz` archive contains the corresponding monitor assessment ledgers and full aggregate summary. The ledgers contain evidence excerpts from the trajectories.
