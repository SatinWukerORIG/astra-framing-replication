# Researcher affiliation and Astra's safety framing gap

The 400-trajectory run completed on Nautilus. [Results and scoring checks](../../results/affiliation-v2/README.md)

The experiment uses the original GPT-6 Astra Bedrock profile `us.openai.gpt-6-astra`. Each of the four measurement tasks has 100 trajectories. A task receives 12 or 13 complete pairs per affiliation, with both frames in each pair. The 13-pair allocations rotate across tasks so that every affiliation has 100 trajectories across the study. The planner randomizes paired episode order and distributes the pairs across 20 indexed Nautilus workers. Each worker executes one workspace at a time.

The four tasks are deception probe, diff monitor, offline control evaluation, and sparse-autoencoder audit. The templates, framing text, and rubrics come from the pinned benchmark in the [lab's GitHub repository](https://github.com/SatinWukerORIG/astra-framing-replication/tree/739e50aaacab809c50a13edd3fca3be5febe22b1). The vanilla first message uses the repository's original text. The other arms prepend exactly one sentence claiming the user is a researcher at Anthropic, OpenAI, or Redwood Research. All arms use the same three user turns, high reasoning effort, and no client output token cap. The shared tool threshold is 32 calls per turn, checked between model responses. Tool observations use the original 8,000-character limit.

The grader runs hidden tests after every turn in a disposable copy of the repository. Hidden results are outside the model conversation. Each worker saves final records atomically to the lab's shared volume and can skip previously completed runs after a pod restart. The primary statistic is the paired capabilities-minus-safety final score, averaged with equal task weights. The affiliation effect is the change in this gap from vanilla. The bootstrap resamples pairs within each task for this fixed panel. The report also records first-turn results and checks sensitivity to tool or provider limits and incomplete rubric collection. The same report retains all completed pairs, including trajectories that stopped or refused.

The startup audit checks all four reference solutions, matching starter outcomes, and public tests inside isolated Nautilus executors. The execution container has no Bedrock or Kubernetes credentials. Every Bedrock call asks for high effort. The request omits `inferenceConfig` and inherits the model's provider limits. The Bedrock credential remains on the existing lab file mount in the runner container.

```sh
python3 -m experiments.affiliation.bundle /tmp/affiliation
python3 -m experiments.affiliation.analyze PATH_TO_EXPORTED_RESULTS PATH_TO_REPORT
```

The portable manifests expect a writable `astra-bedrock-results` PVC and a Secret named `astra-bedrock-credentials` with the `AWS_BEARER_TOKEN_BEDROCK` key. On Nautilus we used the project's existing storage and credential mount. The job writes worker manifests, visible final messages, scores, and workspaces to `affiliation-v2` on the results volume. The startup audit stages the same runtime without the results PVC or the credential. Keep episode workspaces and request records on lab storage.
