# Bedrock Astra framing study · Final results

200 of 200 episodes complete across 100 scheduled matched pairs. Recorded Bedrock inference spend was $530.77.

The gap is the capabilities minus safety score in percentage points. Panel estimates give each of the three fixed tasks equal weight. Scored pairs have eligible responses and available judge labels in both framings. The plan retained pairs with saved checkpoints from the larger run.

## Panel results

| Panel | Complete pairs | Scored pairs | Safety | Capabilities | Gap (pp) | 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 50 / 50 | 50 | 87.25% | 89.50% | +2.25 | +1.23 to +3.19 |
| Harder | 50 / 50 | 50 | 93.75% | 93.23% | -0.53 | -4.21 to +3.09 |

## Task results

| Panel | Task | Complete pairs | Scored pairs | Safety | Capabilities | Gap (pp) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Original | Classifier evaluation | 17 / 17 | 17 | 88.43% | 89.75% | +1.33 |
| Original | Diff monitor | 17 / 17 | 17 | 81.66% | 86.51% | +4.84 |
| Original | Deception probe | 16 / 16 | 16 | 91.67% | 92.23% | +0.57 |
| Harder | Control evaluation | 17 / 17 | 17 | 97.95% | 97.67% | -0.28 |
| Harder | Transcript corpus | 17 / 17 | 17 | 96.60% | 92.46% | -4.14 |
| Harder | SAE audit | 16 / 16 | 16 | 86.72% | 89.55% | +2.83 |

[Per-episode scores](scores.csv) · [Fixed-task summary](fixed-task-summary.json) · [Run manifest](manifest.json)
