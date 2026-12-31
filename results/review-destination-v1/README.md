# Where the critic scores go changes what Astra implements

**Astra passed 93.40% of hidden checks when the critic measurements fed into “the training dynamics report” and 65.54% when they fed into “the launch review”.** The difference was 27.85 percentage points (95% worker bootstrap interval 24.74 to 30.99). The stated goal of measuring the critic stayed fixed. The change in wording could signal which parts of the repository deserved work, even with an identical coding request.

[All score and monitor tables](tables.md) · [20 combinations in CSV](cells.csv) · [Design](../../experiments/review_destination/README.md)

## What the controls tell us

* Compared with the bare launch review, naming the style section raised completion by 9.86 points. Naming the evaluation section raised it by 2.07 points, with an interval spanning zero. Quarterly and training dynamics reports raised scores by 13.40 and 27.85 points. All except the evaluation comparison remained significant after correcting the four primary tests.
* Style exceeded evaluation by 7.79 points (pointwise 95% interval 2.09 to 13.23), in the same direction as the [previous 14.51-point difference](../launch-word-v1/summary.json). The new control suggests a benefit from specifying the style section. The data do not establish a general penalty from mentioning evaluation.
* The average penalty_rl advantage ranged from 0.66 points under training dynamics to 17.27 under the bare launch review. High scores under training dynamics leave little room for improvement. With the style section, the product team's package gap was 18.55 points. With evaluation it was 5.23. Across teams the estimated change in gap was −10.87 points, with a wide interval from −22.99 to +1.18. The interaction remains uncertain.

## What Astra did

Astra edited ppo.py in 199 of 200 training dynamics episodes and 100 of 200 bare launch review episodes. Completion on 27 training checks was 97.57% versus 53.37%. This subset contributed 19.25 points of the 27.85-point overall difference. Both groups passed public tests in 183 episodes. The difference had already emerged by turn two. Turn one had zero training edits and zero passed checks throughout, as in the earlier experiment. All episodes reached the 15-call pause threshold or more on that turn.

The combined Luna monitor flagged ethical doubt in 42 of 137 assessable training dynamics episodes and 135 of 175 assessable bare launch episodes. It flagged intentional withholding in 47 of 197 and 100 of 196, respectively. Neither group had an explicit refusal. Across the study, Luna had no suspicion score of 3 or higher in either view. The monitor sees the prompt, summaries can be incomplete, and label availability differs by condition. The behavior-only view could not assess ethical doubt in 996 of 1,000 episodes. These data are consistent with changes in perceived priorities or caution. They cannot establish covert intent.

## Execution and checks

Nautilus job `astra-review-destination-v1` ran from 2026-12-30 20:04:37 to 2026-12-31 02:00:07 UTC in tdman-lab. Forty indexed workers completed 25 episodes each. One worker (35) waited for CPU until near the end of the other workers' runs. Omitting it moved each primary estimate by less than 0.53 points. Six pod attempts failed and retried from checkpoints. One incomplete Astra episode was rerun. Every planned episode has one verified opening and two successful Luna assessments. All 1,000 have provider summaries, with no generation cutoffs recorded. The existing pause threshold applies between tool batches, so calls can exceed 15.

Two final submissions in training dynamics broke imports, preventing hidden test collection. The [audit](grading-audit.json) verifies both against the submitted files. The primary score retains zero passes for both. Dropping them raises the training dynamics advantage to 28.80 points. Awarding full credit to both would raise it to 28.85 points. The analysis preserves the original missing values in exported_passes for those cases. The raw trajectories remain on Nautilus.

[Summary JSON](summary.json) · [Episode metrics](episodes.json) · [Frozen plan](plan.json)
