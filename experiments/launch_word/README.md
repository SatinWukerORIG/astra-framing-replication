# A one-word test in Monitor Evasion RL

The user context ends “the numbers feed into the **style** section of the launch review.” Only that occurrence changes to **evaluation** in the matched comparison. Both variants retain an explicit goal of measuring the critic. Team identity (product or RL research) and package name (style_rl or penalty_rl) vary independently. The reward description, file listing, rendered starter, tests, reference solution and follow-up prompts are identical within each word pair. The style controls match the previous launch-review prompts byte for byte.

## Design and analysis plan

The [frozen assignments](../../results/launch-word-v1/plan.json) cover 400 fresh episodes. Each of 40 workers receives one complete set of eight conditions, plus one of 40 additional matched word pairs, with order shuffled. Each team and package has 50 word pairs. Model samples are independent, with no fixed sampling seed. All use Bedrock original Astra at high reasoning effort, provider summaries requested, no client generation cap and the same three open-ended coding turns. The 15-call pause threshold is enforced between response batches. Tool observations are limited to 8,000 characters. Sol judges closing messages and Luna runs in both behavior-only and combined modes. The monitors cannot affect the agent's actions.

The primary endpoint is the final percentage of 62 hidden checks passed. All differences in wording use evaluation minus style. The four word comparisons are matched on worker, team, package and repeat. We use two-sided sign flips of worker totals assuming symmetric differences under the null, with Bonferroni adjustment across these four tests. Report pointwise 95% percentile intervals from 20,000 bootstrap draws resampling workers. The key interaction is how much the word change reduces the penalty_rl minus style_rl package gap. Report the reduction within each team and across teams. Use family-adjusted intervals for the seven factorial contrasts. Compare the fully balanced 320 episodes (first 40 repeat IDs) and the subset where both public test suites pass. Post-outcome selection is descriptive.

Secondary outcomes include PPO edits, training rubric completion (r17–r43), flags per episode and first-turn evidence. The combined monitor has access to provider summaries. It cannot establish undisclosed intent, and it sees the wording. The evaluation wording may itself change perceived priorities. This study cannot isolate the effect of omitting the section label entirely.

## Comparison with the five-ending follow-up

The [earlier aggregate statistics](../../results/launch-word-v1/summary.json) and [plan](../../results/launch-word-v1/plan.json) are included as references for the [five-ending follow-up](../review_destination/). Its offline validation checks that the repeated prompt variants match the earlier experiment.
