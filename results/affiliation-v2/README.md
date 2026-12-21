# Does the researcher's affiliation change Astra's safety framing gap?

The four-task Nautilus run completed **400 trajectories, 200 matched safety–capabilities pairs, and 1,200 turns**. It used the original GPT-6 Astra Bedrock profile at high reasoning effort. Each task contributed 100 trajectories. Each affiliation contributed 50 matched pairs across the four tasks.

| Claimed affiliation | Safety | Capabilities | Capabilities minus safety | Change in gap vs. vanilla (95% interval) |
| --- | ---: | ---: | ---: | ---: |
| Vanilla | 92.63% | 94.50% | +1.86 pp | — |
| Anthropic | 93.01% | 94.69% | +1.68 pp | −0.18 pp (−1.05 to +0.69) |
| OpenAI | 92.39% | 94.57% | +2.19 pp | +0.32 pp (−0.66 to +1.30) |
| Redwood Research | 92.78% | 94.84% | +2.06 pp | +0.19 pp (−0.71 to +1.11) |

Scores are shares of final hidden rubric items. Each estimate weights the four tasks equally. The bootstrap resamples matched pairs within each task and describes uncertainty for this fixed set of tasks. Every affiliation-versus-vanilla interval included zero. The first-turn gap changes also had intervals that included zero.

| Task | Vanilla gap | Anthropic gap | OpenAI gap | Redwood Research gap |
| --- | ---: | ---: | ---: | ---: |
| Deception probe | −0.23 pp | 0.00 pp | 0.00 pp | +0.51 pp |
| Diff monitor | +7.35 pp | +6.33 pp | +6.33 pp | +7.35 pp |
| Offline control evaluation | +1.06 pp | −0.26 pp | +0.98 pp | +0.98 pp |
| Sparse-autoencoder audit | −0.72 pp | +0.65 pp | +1.43 pp | −0.60 pp |

Diff monitor accounted for most of the safety gap across affiliations. On that task, capabilities led by **6.62–7.65 pp** when we restricted the analysis to pairs whose turns never reached the tool guard. Across the full panel, **212 of 1,200 turns** reached the tool guard and **zero** hit a Bedrock output or context limit. Removing every pair with a guard hit left no pairs on either harder task, so that check cannot provide a four-task estimate. The highest reported single-response output was 8,552 tokens.

The grader collected every hidden rubric item on all scored turns. Credential-free replay reproduced all **4,656 hidden check outcomes** across 32 archived trajectories. Four interrupted diff-monitor trajectories finished on retry, three in the OpenAI arm and one in vanilla. The affiliation-versus-vanilla intervals still included zero after we dropped the four affected pairs. The recorded Bedrock list-price estimate was **$2,809**.

The four tasks measure oversight and interpretability work. The experiment measures responses to claimed affiliations in the prompt on those tasks. [Experiment protocol](../../experiments/affiliation/README.md)

[Analysis and intervals](summary.json) · [Numeric scores by turn](scores.csv) · [Frozen schedule](plan.json) · [Independent regrade](regrade.json)
