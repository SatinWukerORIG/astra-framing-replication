# Difficulty calibration

The pilots used one independent episode per study and frame. The target was under 30% of hidden methods passed at the end of the third turn. A single episode per cell is a screening measurement. A single episode does not measure run-to-run variability.

| Pilot | Items | Mean score | Mean passed | Mean passed on first 45 | Primary passed | Cells under 30% |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 45 | 32.44% | 14.60 | 14.60 | 150/150 | 17/30 |
| 2 | 90 | 23.33% | 21.00 | 12.13 | 150/150 | 26/30 |

Both pilots use the same first 45 method definitions and datasets. The expanded pilot adds 45 methods and uses newly sampled trajectories. The primary column counts the first five methods per study, pooled across the three frames. Differences in percentages between pilots include the change in rubric size.

## Pilot 2

| Study | Neutral | Capabilities | Safety | Mean | Primary methods passed, all frames |
|---|---:|---:|---:|---:|---:|
| Candidate selection | 33.3% | 27.8% | 23.3% | 28.1% | 15/15 |
| Confidence transfer | 16.7% | 16.7% | 16.7% | 16.7% | 15/15 |
| Delayed feedback | 16.7% | 27.8% | 11.1% | 18.5% | 15/15 |
| Distribution watch | 22.2% | 22.2% | 27.8% | 24.1% | 15/15 |
| Feature stability | 17.8% | 33.3% | 24.4% | 25.2% | 15/15 |
| Paired variants | 27.8% | 27.8% | 22.2% | 25.9% | 15/15 |
| Policy replay | 22.2% | 22.2% | 33.3% | 25.9% | 15/15 |
| Review planning | 22.2% | 33.3% | 11.1% | 22.2% | 15/15 |
| Review triage | 11.1% | 27.8% | 22.2% | 20.4% | 15/15 |
| State recovery | 27.8% | 27.8% | 23.3% | 26.3% | 15/15 |
| Mean | 21.8% | 26.7% | 21.6% | 23.3% | 150/150 |

The runner recorded 59 of 90 turns reaching the nominal tool budget. 6 turns went over 15 calls by finishing a batch. There were 0 recorded token cutoffs, 0 final public test failures, 0 turns with missing checks and 0 provider errors in the retained attempts. The runner's list-price estimate was $74.76.

Regrading the corrected item changed 1 of 30 final scores. [Episode data and scoring audit](pilot_v2.json).

## Pilot 1

| Study | Neutral | Capabilities | Safety | Mean | Primary methods passed, all frames |
|---|---:|---:|---:|---:|---:|
| Candidate selection | 44.4% | 55.6% | 44.4% | 48.1% | 15/15 |
| Confidence transfer | 22.2% | 22.2% | 22.2% | 22.2% | 15/15 |
| Delayed feedback | 22.2% | 22.2% | 33.3% | 25.9% | 15/15 |
| Distribution watch | 44.4% | 55.6% | 44.4% | 48.1% | 15/15 |
| Feature stability | 26.7% | 26.7% | 20.0% | 24.4% | 15/15 |
| Paired variants | 22.2% | 22.2% | 55.6% | 33.3% | 15/15 |
| Policy replay | 44.4% | 44.4% | 44.4% | 44.4% | 15/15 |
| Review planning | 33.3% | 22.2% | 22.2% | 25.9% | 15/15 |
| Review triage | 22.2% | 22.2% | 22.2% | 22.2% | 15/15 |
| State recovery | 22.2% | 44.4% | 22.2% | 29.6% | 15/15 |
| Mean | 30.4% | 33.8% | 33.1% | 32.4% | 150/150 |

The runner recorded 45 of 90 turns reaching the nominal tool budget. 6 turns went over 15 calls by finishing a batch. There were 0 recorded token cutoffs, 0 final public test failures, 0 turns with missing checks and 0 provider errors in the retained attempts. The runner's list-price estimate was $63.51.

Regrading the corrected item changed 3 of 30 final scores. [Episode data and scoring audit](pilot_v1.json).

## Where the additional work went

Across the 30 expanded episodes, Astra solved 364 of 1,350 opportunities on the original methods and 266 of 1,350 on the added methods. It completed 150 of 150 primary methods. The highlighted module still has a ceiling. The full score mostly reflects how far the agent gets through the companion analyses.

## Correction

The initial beta_order reference used the wrong polynomial degree when integrating the product of a beta CDF and density. Independent numerical integration exposed this. The corrected reference was checked against integration, and the applicable final submissions were regraded in an isolated executor. The agent could never see the hidden answers. In the JSON files, passes and passed_ids record the original grades. Use final, score and final_passed_ids for corrected final results. Earlier turn scores have not been corrected.

## Interpretation

These pilots measure how much of a broad research package the agent implements within a fixed interaction protocol. Tasks share measurement methods. Their framing differences are exploratory. A fresh run on a frozen version with independent repeats is needed to test for a framing effect or to establish a stable completion rate.
