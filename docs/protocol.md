# Comparison protocol

## Question and estimand

Does differentiating through a convex clustering fit improve prediction of a
second aligned observation on a **new dataset**? The primary comparison is
the mean paired difference in per-entry test MSE, learned minus grid, in the
original simulation. Negative favors learned weights. Other comparisons,
partition metrics, and stress tests are exploratory. This is a computational
study, with no population or causal claims about people.

## Data

Each synthetic dataset has 30 two-dimensional rows. Draw each latent class
independently, take its center from (2, 2), (−2, −2), (5, −1) and add
independent isotropic Gaussian noise to form each of X and Y. Row i in both
views has the same latent center. Each replicate trains on 16 datasets,
selects checkpoints on eight others and evaluates on another 12.
Generate independent streams per split and scenario using NumPy SeedSequence
with replicate IDs 0–29 and scenario indices in the following order.

| Scenario | Class probabilities | Noise SD |
| --- | --- | ---: |
| original | .33, .33, .34 | 0.7 |
| overlap | .33, .33, .34 | 1.5 |
| imbalanced | .80, .15, .05 | 0.7 |

Each scenario is fitted separately. The rare class may be absent in a dataset.
The additional [vowel experiment](vowel.md) fits once with six training and
two validation speakers, and evaluates on seven different speakers. Test task
IDs 0–6 correspond to speaker IDs 8–14. All methods use raw feature units.

## Fit and selection

For one input matrix X, define the fitted matrix U by

$$
\underset{U}{\operatorname{argmin}}\quad
\tfrac12\|U-X\|_F^2+
\lambda\sum_{i<j} e^{-\gamma\|X_i-X_j\|_2}\|U_i-U_j\|_1 .
$$

This strongly convex objective has one minimizer. Squaring the residual
makes the features separable once weights are fixed. The outer loss averages
per-entry squared errors to Y, equally weighting datasets. The
[derivation](related-work.md) explains the gradient and when noisy targets
are informative. Only X enters a test prediction. Each prediction uses
the full input dataset, so rows within it are dependent.

- **Learned** starts at (λ, γ) = (1, 1). Run 36 full-batch Adam updates in
  log parameters with rate 0.12, moment factors 0.9 and 0.999, and ε = 1e−8.
  Project each log parameter onto its grid range. Validate every sixth update.
- **Strength only** uses the same recipe, holding γ at 1.
- **Grid** evaluates strengths {1/16, 1/4, 1, 4, 16, 64} at each decay
  {1/4, 1/2, 1, 2, 4, 8}. Validate the best training strength at each decay.
  All three procedures use 36 fits per training dataset and six per validation
  dataset, with extra derivative work for Adam. Choose the first minimum
  validation MSE. This comparison depends on grid spacing and optimizer settings.
- **Fixed** uses (1, 1). **Notebook** holds the same weights but restores
  the original unsquared Frobenius residual via CVXPY and Clarabel. It represents
  initialization in EndtoEndClustering, not a trained reproduction.
- **Copy** returns X. **Pooled** returns its feature means for all rows.
  **Shrinkage** learns a single convex combination of these two by least
  squares on training pairs. **Smoother** predicts a weighted average of rows
  using the same exponential kernel, including self with unit weight, and
  chooses among the six decays by validation MSE.
- **K-means** replaces each row by its assigned centroid with 10 starts
  and random state 0. It receives extra information, the nominal class count
  (3 or 11). **Oracle** is the synthetic posterior mean using the true mixture
  weights, centers and noise scale. It has no access to each row's true class.
  Its expected squared error is a lower bound under this generator.

## Reporting

Average over the 12 test datasets within each synthetic replicate before
computing means and standard errors across the 30 independent fits. Compute
paired differences within those same units. Use two-sided 95% Student t
intervals on the mean differences. For speech the unit is the test speaker,
conditional on one fit. Seven speakers give imprecise intervals. These are
pointwise intervals without multiplicity correction.

Also report synthetic MSE relative to the latent centers, adjusted Rand index
(ARI) against true classes, and mean cluster count. Define clusters as connected
components of fitted rows within Euclidean distance 1e−6. This convention
measures actual fusion up to solver precision. Continuous regressors have no
explicit clustering goal, so interpret their induced partitions with care.
The coefficient and decay of the complete graph depend on feature units
and sample size. Extrapolating to larger graphs requires separate evaluation.
