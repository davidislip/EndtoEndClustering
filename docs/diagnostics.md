# What changes when the graph or data shift?

These are exploratory analyses of the original test tasks, performed after
the primary comparison. The [script](../src/e2cluster/diagnostics.py)
reuses the learned parameters and changes one aspect of evaluation at a time.
All differences below are target MSE with the change minus target MSE
without it. Intervals pair results by independent fit.

## Rotate the feature axes

Rotate every test input by 45°, predict and rotate the fitted rows back.
Distances, graph weights and squared residuals are invariant to this
transformation. The coordinatewise absolute differences in the fusion
penalty change. In particular, the contrasts from (2, 2) to the other two
centers each become aligned with a single axis. This is a property of
these centers. The rotation uses geometry known to the simulator and
cannot be assumed to help on other problems.

| Scenario | Rotated minus original axes [95% CI] |
| --- | ---: |
| Original | −0.0128 [−0.0164, −0.0091] |
| Overlap | −0.1527 [−0.1791, −0.1264] |
| Imbalanced | −0.0087 [−0.0113, −0.0060] |

## Transfer parameters across regimes

Use strength and decay learned on the original simulation with the same
replicate ID. Compare against the parameters fitted within each scenario.
When noise SD increases from 0.7 to 1.5, transfer costs **0.2211**
[0.1846, 0.2576] in target MSE. For the changed class proportions, transfer
slightly improves MSE by 0.0046 [0.0010, 0.0083]. These results suggest
sensitivity to noise scale. Only two shifts were tested.

## When a nominal class is missing

In the imbalanced scenario each dataset draws 30 labels independently.
K-means always forms three groups. The gap is larger when a class is absent,
though it also appears when all three are observed. The following are
descriptive averages by dataset, with no adjustment for the shared fit.

| Observed classes | Datasets | Learned | K-means |
| ---: | ---: | ---: | ---: |
| 2 | 79 | 0.5484 | 0.7054 |
| 3 | 281 | 0.5773 | 0.6212 |

[Per-task scores](../results/diagnostics.csv) include the number of observed
classes for stratification. Labels never enter the learned predictor.
