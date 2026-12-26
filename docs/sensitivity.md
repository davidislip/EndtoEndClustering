# Does the search method explain the gain?

The main comparison used a fixed grid. After seeing those results, we added
a derivative-free optimizer that can move between grid points. This is an
exploratory check on the same held-out tasks. It supplies no new independent
replication.

We ran bounded Nelder–Mead on the same training MSE in log parameters.
The initial simplex uses (λ, γ) values (1, 1), (2, 1) and (1, 2).
After each six function evaluations, save the lowest training loss seen
so far and score its parameters on validation. Choose the first minimum over
six checkpoints. An incumbent can repeat. This gives the same ceiling of 36
training and six validation evaluations per dataset as Adam and the grid.
Differentiation adds work beyond solving each training problem.

| Scenario | Learned minus grid | Learned minus Nelder–Mead | 95% paired interval vs Nelder–Mead |
| --- | ---: | ---: | ---: |
| Original | −0.0162 | −0.0032 | [−0.0082, +0.0017] |
| Overlap | −0.1377 | −0.0103 | [−0.0204, −0.0002] |
| Imbalanced | −0.0058 | +0.0038 | [+0.0010, +0.0066] |
| Vowel | +0.0058 | +0.0054 | [−0.0006, +0.0114] |

Values are differences in target MSE. Negative favors gradient learning.
Intervals use the [main protocol](protocol.md) and are unadjusted for
multiple comparisons. The original advantage over a coarse grid shrinks
substantially against adaptive search. The direction varies by scenario.
With only two hyperparameters, these results support tuning the graph but
offer little evidence of a consistent advantage for differentiation.

The [per-task data](../results/sensitivity.csv) include the selected
parameters, checkpoint and validation error. Run
`python -m e2cluster.sensitivity results` in the study environment to regenerate
them using the original splits and print paired differences and intervals.
