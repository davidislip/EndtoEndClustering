# Does fusion geometry matter?

The [rotation check](diagnostics.md) exposed sensitivity to the feature axes.
We therefore repeated the [adaptive search](sensitivity.md) with Euclidean
fusion. This follow-up is exploratory. It uses the same held-out tasks.

The main model sums absolute coordinate differences on each edge. Replacing
that term by the Euclidean norm encourages whole rows to fuse together. For
any orthogonal transformation, rotating both data and fitted rows leaves
the residuals, kernel weights and Euclidean fusion cost unchanged. Uniqueness
of the minimizer implies the fit rotates with the data.

Both variants use the same bounded Nelder–Mead procedure, starting simplex,
training datasets and validation schedule. Each selects its own strength
and decay. Comparing them isolates the change of penalty under this tuning
recipe. It does not estimate the effect of changing the penalty while keeping
the numerical values of both parameters fixed.

## Held-out MSE

| Setting | L1 | L2 | L2 minus L1 [95% paired interval] |
| --- | ---: | ---: | ---: |
| Original | 0.5924 | 0.5854 | −0.0070 [−0.0127, −0.0013] |
| Overlap | 3.7421 | 3.6330 | −0.1091 [−0.1253, −0.0930] |
| Imbalanced | 0.5671 | 0.5640 | −0.0031 [−0.0061, −0.0002] |
| Vowel | 0.0815 | 0.0806 | −0.0009 [−0.0019, +0.0002] |

Euclidean fusion gave lower mean error on all three simulations. The
largest reduction occurred with overlapping classes. There, the estimated
effect of changing the norm was larger than the difference between Adam
and adaptive search for the L1 model. For speech the interval spans zero.
These intervals follow the [main protocol](protocol.md) without multiplicity
adjustment. The additional search covers only prediction error.

## Numerical check

The [implementation](../src/e2cluster/isotropic.py) represents Euclidean
norms as second-order cones in CVXPY. It solves with Clarabel and retries
with SCS if the first solution fails verification. Let B be the oriented
edge incidence matrix, D = BU the fitted differences and c the vector of
nonnegative weights. Project the signed cone dual vectors onto Euclidean
balls of radii c to obtain feasible edge forces P. The primal minus dual
objective is

$$
\tfrac12 \|U-X+B^\top P\|_F^2 +
\sum_e \left(c_e \|D_e\|_2 - P_e^\top D_e\right).
$$

We require a gap per matrix entry at most $10^{-7}$, allowing negative
roundoff down to $-10^{-12}$. Strong convexity bounds the root mean
square distance to the exact inner solution by $\sqrt{2\cdot10^{-7}}$.
This certificate concerns the fit at fixed weights. It gives no guarantee
that the outer search found a global optimum.

The [results file](../results/isotropic.csv) stores the largest gap per
entry across training, validation and test solves for each replicate.
