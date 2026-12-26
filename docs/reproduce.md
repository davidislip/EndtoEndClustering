# Reproducing the study

Run commands in the repository root. The reported run used CPU arithmetic
on Windows x86-64, Python 3.12.16 and uv 0.14.0. The [lockfile](../uv.lock)
records the dependency versions. The main benchmark uses double precision.
One worker suffices for every step. The optional Euclidean comparison accepts
more workers for independent fits.

## Full run

~~~sh
uv sync --locked --python 3.12
uv run --locked python -m e2cluster.benchmark --seeds 30 --vowel
uv run --locked python -m e2cluster.report
uv run --locked python -m e2cluster.sensitivity
uv run --locked python -m e2cluster.diagnostics
uv run --locked python -m e2cluster.isotropic --workers 6
~~~

The first command after setup downloads the [UCI file](vowel.md) to
`runs/data` and verifies its SHA-256. Omit `--vowel` for synthetic data only.
Fresh outputs go to `runs/study`. Use an empty directory for another run
with `--output DIRECTORY` on the benchmark and pass that directory as the
first positional argument to each subsequent command. The isotropic
comparison reads the sensitivity results. A single replicate is useful for
a smoke test and gives no interval on the synthetic mean.

## Inspect the evidence

The published files live in [results](../results). Each score is a dataset
average. Synthetic task IDs restart within each scenario and seed. The UCI
seed field is 0 for its single fit. Join scores on scenario, seed and task,
adding method when comparing different runs of the same estimator.

| File | Contents |
| --- | --- |
| [scores.csv](../results/scores.csv) | Test scores by method for 1,080 simulated datasets and seven speakers |
| [tuning.csv](../results/tuning.csv) | Six validation candidates per tuned method and fit, with a selection flag |
| [summary.csv](../results/summary.csv) | Method means, learned-minus-method differences, standard errors and intervals |
| [sensitivity.csv](../results/sensitivity.csv) | Adaptive search versus gradient learning on aligned tasks |
| [diagnostics.csv](../results/diagnostics.csv) | Fixed-weight rotation and transfer checks on synthetic data |
| [isotropic.csv](../results/isotropic.csv) | Euclidean and absolute fusion errors with matched search |

In the tuning file, step is an Adam update number or a one-based index into
the decay grid. Strength 0 for the smoother denotes an unused parameter.
Latent MSE is empty for speech. The summary's n counts independent fits or
test speakers. The primary protocol is recorded in commit
[cc19611](https://github.com/davidislip/EndtoEndClustering/commit/cc19611).
The adaptive search, rotation, transfer, subgroup and Euclidean checks were
added after the main run. Treat them as exploratory.

## Verify

~~~sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked jupyter nbconvert --execute --to notebook --output-dir runs "Getting Started.ipynb" EndtoEndClustering.ipynb
~~~

Tests compare graph cuts to CVXPY, check finite differences, change test
targets to detect leakage, exercise the UCI loader with offline fixtures
and reproduce saved predictions and summaries. [Continuous integration](../.github/workflows/study.yml)
also executes the notebooks and a small synthetic run. Cross-platform solver
and floating-point differences can affect near-ties, optimizer paths and
rendered pixels. Compare numeric outputs before comparing file hashes.

To check the alternative implicit gradient implementation, install the
optional dependencies and retain them during commands with `--extra layers`.
Windows may need C++ build tools for diffcp. CVXPYLayers 1.2.0 is pinned to
avoid a dependency without a Windows wheel. Its NumPy adapter can emit
deprecation warnings.

~~~sh
uv sync --locked --extra layers
uv run --locked --extra layers pytest -q
uv run --locked --extra layers jupyter nbconvert --execute --to notebook --output-dir runs EndtoEndClustering.ipynb
~~~

For interactive use, select the Python executable from `.venv` in a notebook
editor. Keep credentials, raw downloads, virtual environments and executed
notebook copies out of commits. The tracked notebooks are output-free.
