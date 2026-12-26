# Learning how much to pool

Given one noisy measurement of each item, can we predict a second measurement by
shrinking similar items toward one another? The study learns two numbers across
training datasets. They control the strength of the shrinkage and how quickly
it weakens with distance. At prediction time, the estimator uses the first
measurement of every item in a new dataset.

## What a second measurement teaches

[Tan and Witten, §3.2](https://arxiv.org/pdf/1503.08340) study how accurately
convex clustering estimates a latent mean matrix. Here a noisy replicate can
stand in for that matrix during training. Write the replicate as $Y=M+E$.
If $\mathbb E[E\mid X,M]=0$ and second moments are finite, expanding the
square for a fixed predictor $f$ gives

$$
\mathbb E\|f(X)-Y\|_F^2
=\mathbb E\|f(X)-M\|_F^2+\mathbb E\|E\|_F^2.
$$

The second term is the same for every predictor. This is the squared-loss
argument behind [Noise2Noise](https://proceedings.mlr.press/v80/lehtinen18a).
It applies to independently perturbed synthetic pairs. In speech, two frames
of one utterance can share noise or reflect a change in articulation. Prediction
error there measures how well one frame predicts another. In either case,
even very close estimates of one common mean may all differ slightly and
produce many distinct clusters. Partition recovery needs its own evaluation.

## What the graph controls

[Hocking et al., §2](https://www.di.ens.fr/~fbach/419_icmlpaper.pdf) show
that an $\ell_1$ fusion penalty separates across features. Each feature can
fuse different groups of items. Rotating the data can therefore change the fit
even when Euclidean distances are unchanged. Their proof that groups stay
merged along the path assumes uniform weights. We cannot assume a hierarchy
for the distance-dependent weights used here.

[Chi and Lange, §7](https://arxiv.org/pdf/1304.0499) combine a nearest-neighbor
graph with a Gaussian kernel. This study keeps all pairs and uses
$c_{ij}=\lambda\exp(-\gamma d_{ij})$ with $d_{ij}=\|x_i-x_j\|_2$, the
**unsquared** distance. The graph has $n(n-1)/2$ edges. Increasing $\gamma$
favors nearby items and reduces total edge weight at fixed $\lambda$.
When distances concentrate near a common $d$, many parameter pairs have
nearly the same $\log\lambda-\gamma d$. Similar prediction errors can
therefore accompany different learned parameters.

## How to tune and differentiate the fit

[Rosen and Xu, §5](https://arxiv.org/pdf/2605.24673) (2026 preprint) argue
for tuning graph affinities alongside fusion strength. The
[training code](../src/e2cluster/training.py) separates two questions.
Fixing $\gamma$ tests the benefit of learning distance decay.
Searching a grid over both parameters tests whether gradients improve on
another way to tune the same model.

[Wang, Yao and Allen](https://onlinelibrary.wiley.com/doi/10.1111/biom.13860)
incorporate auxiliary measurements into the clustering objective itself.
Our study uses the second measurement only in the outer loss. This resembles
[Ghosh et al.](https://arxiv.org/abs/2207.08939), who learn a sparsity
operator from noisy and clean examples. We constrain the operator to
weighted pairwise differences and train against noisy targets.

The original notebooks use the general differentiable convex layers of
[Agrawal et al.](https://proceedings.neurips.cc/paper/2019/hash/9ce3c52fc54362e22053399d3181c638-Abstract.html).
With squared residuals and $\ell_1$ fusion, each feature is a graph total
variation problem. [Bach, §§6.2 and 9.1](https://arxiv.org/pdf/1111.6453)
connects this penalty to graph cuts and describes the recursive solver.
[Djolonga and Krause, §4](https://papers.neurips.cc/paper_files/paper/2017/file/192fc044e74dffea144f9ac5dc9f3395-Paper.pdf)
derive an approximate blockwise Jacobian for graph cuts.

The [model](../src/e2cluster/model.py) uses a local derivative. For feature
$k$, sum the optimality conditions over all items $B$ sharing a fitted value
$u_B$. Internal edge terms cancel in pairs, leaving

$$
u_B=\frac{1}{|B|}\left(
\sum_{i\in B}x_{ik}-
\sum_{i\in B,\,j\notin B} c_{ij}\operatorname{sign}(u_B-u_j)
\right).
$$

While blocks and signs stay fixed, differentiate only the edge coefficients.
Their derivatives with respect to $\log\lambda$ and $\log\gamma$ are $c_{ij}$
and $-\gamma d_{ij}c_{ij}$ respectively. At a fusion boundary the two sides
can have different derivatives. A finite difference crossing that boundary
can disagree with either side. When the entire feature is fused throughout
a neighborhood, its gradient vanishes.
