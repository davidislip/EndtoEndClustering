# End-to-end convex clustering

**Can a second noisy measurement teach us which observations to pool?**
This study learns two parameters from pairs of datasets. At test time the model
sees just the first view of a new dataset and predicts the second. It can give
several rows exactly the same prediction, forming a cluster without a specified
number of groups.

![Three panels showing observations, movement toward fitted groups, and the held-out noisy measurements](results/example.png)

*First held-out dataset from synthetic replicate 0. Lines trace each row to its
prediction. Green area counts coincident predictions, and orange crosses mark
latent centers available only for evaluation.*

## Findings

On the original Gaussian mixture, learning both parameters reduced held-out
mean squared error (MSE) from **0.6174 to 0.5892** compared with learning
strength alone. It won 29 of 30 fits. The paired difference was −0.0282 [95% interval −0.0337,
−0.0228] across 30 independent fits.

How much does the optimizer matter? Both Adam and grid search tuned both
parameters. Adam beat the grid in 27 of 30 fits with a mean difference
of −0.0162 [−0.0246, −0.0077]. Against adaptive Nelder–Mead search, it won
only 14 of 30 and the difference shrank to −0.0032 [−0.0082, +0.0017].
**The evidence for tuning is stronger than the evidence for any particular
optimizer.** These comparisons use a fixed budget. Adam selected its last
checkpoint in 23 of 30 original fits, so convergence is an open question.

| Test setting | Learned | Grid | K-means with nominal K | Copy input | Learned ARI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original mixture | 0.5892 | 0.6054 | 0.5597 | 0.9929 | 0.945 |
| Greater overlap | 3.7318 | 3.8695 | 3.3674 | 4.4291 | 0.288 |
| Imbalanced classes | 0.5709 | 0.5768 | 0.6397 | 0.9780 | 0.961 |
| Vowel frames | 0.0869 | 0.0811 | 0.0804 | 0.0938 | 0.822 |

The first four numeric columns are MSE in each dataset's own units, lower
is better. The last is adjusted Rand index (ARI) for the learned model,
higher is better. Compare methods within a row.

- **Prediction and clustering can disagree.** With more overlap, the learned
  model improved on grid MSE but produced 15.4 groups on average for three
  classes. A simple kernel smoother predicted better still.
- **K-means is a strong comparator.** It had lower error on the original and
  overlapping mixtures. In the imbalanced setting, 79 of 360 datasets lacked
  one class, yet K-means always formed three groups.
- **Fusion geometry matters.** With matching adaptive searches on overlapping
  classes, replacing absolute coordinate differences with Euclidean distances
  reduced MSE from 3.7421 to 3.6330 in a follow-up comparison.
- **Speech results are uncertain.** On seven unseen speakers, the learned
  minus grid interval was [âˆ’0.0006, +0.0122]. The targets are later frames
  of speech, so this experiment measures prediction of correlated observations.

![Differences in test MSE between learned tuning and grid search](results/paired.png)

*Each dot represents one fit or one held-out speaker, arranged vertically
by index. Diamonds show mean differences with paired 95% intervals.
Horizontal scales vary by panel.*

[All metrics and intervals](results/README.md) Â· [Adaptive search](docs/sensitivity.md)
Â· [Rotation and transfer checks](docs/diagnostics.md) Â· [Euclidean fusion](docs/isotropic.md)

## How it works

For each pair of rows, the weight is $\lambda\exp(-\gamma\|x_i-x_j\|_2)$.
A weighted absolute-difference penalty pulls fitted coordinates together
while a squared residual penalizes movement away from the input. We solve
each feature with graph cuts and differentiate the fitted values locally.
The training signal is the error on the paired view. No class labels or
latent centers enter the optimizer.

The original [2022 notebooks](https://github.com/davidislip/EndtoEndClustering/tree/068d495)
optimized on the view labeled test. Here whole datasets are held out,
and training, validation and evaluation have separate roles. Squared
residuals make the inner solution unique and support the noisy-target
argument. The tables retain the original unsquared objective at its
initial weights as a reference.

Read the [protocol](docs/protocol.md), [literature and gradient derivation](docs/related-work.md)
and [UCI data notes](docs/vowel.md). The complete graph is designed for these
small datasets. Changing units, sample count, noise or orientation can
change the appropriate weights.

## Run it

With [uv](https://docs.astral.sh/uv/) installed, run from the repository root.
The short run requires no dataset download after installation.

~~~sh
uv sync --locked --python 3.12
uv run --locked pytest -q
uv run --locked python -m e2cluster.benchmark --seeds 1
uv run --locked python -m e2cluster.report
~~~

For an interactive introduction, open [Getting Started](Getting%20Started.ipynb)
and [EndtoEndClustering](EndtoEndClustering.ipynb) with the project kernel.
The optional `layers` extra enables a PyTorch/CVXPYLayers gradient check.
The [reproduction guide](docs/reproduce.md) covers the full run, optional
dependencies, raw output files and verification.
