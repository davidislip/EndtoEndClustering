"""Reproducible head-to-head comparison on independent datasets."""

import argparse
import csv
from dataclasses import asdict
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist, pdist
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from threadpoolctl import threadpool_limits

from .data import SCENARIOS, Task, generate
from .model import predict
from .training import mse, select, shrinkage, smoother, tune
from .vowel import load_vowel


class Notebook:
    """Original unsquared inner loss at the network's initial parameters."""

    def __init__(self, shape):
        i, j = np.triu_indices(shape[0], 1)
        self.x = cp.Parameter(shape)
        self.weights = cp.Parameter(len(i), nonneg=True)
        self.u = cp.Variable(shape)
        fusion = self.weights @ cp.norm1(self.u[i] - self.u[j], axis=1)
        self.problem = cp.Problem(cp.Minimize(cp.norm(self.u - self.x, "fro") + fusion))

    def __call__(self, x):
        self.x.value = x
        self.weights.value = np.exp(-pdist(x))
        self.problem.solve(solver="CLARABEL", warm_start=False)
        if self.problem.status != cp.OPTIMAL:
            raise ArithmeticError(self.problem.status)
        return self.u.value


def partitions(fit, tol=1e-6):
    """Connected components under a fixed absolute Euclidean threshold."""
    return connected_components(cdist(fit, fit) <= tol, directed=False)


def predictions(x, choices, mixture, notebook, coefficient):
    yield "copy", x
    yield "pooled", np.broadcast_to(x.mean(0), x.shape)
    yield "shrinkage", x.mean(0) + coefficient * (x - x.mean(0))
    kmeans = KMeans(n_clusters=3 if mixture else 11, n_init=10, random_state=0).fit(x)
    yield "kmeans", kmeans.cluster_centers_[kmeans.labels_]
    yield "notebook", notebook(x)
    yield "fixed", predict(x, 1, 1)
    for method, choice in choices.items():
        if method == "smoother":
            yield method, smoother(x, choice.decay)
        else:
            yield method, predict(x, choice.strength, choice.decay)
    if mixture:
        yield "oracle", mixture.posterior(x)


def evaluate(splits, mixture, notebook):
    coefficient = shrinkage([t.pair for t in splits["train"]])
    trajectories = tune(*[[t.pair for t in splits[k]] for k in ("train", "validation")])
    choices = {k: select(v) for k, v in trajectories.items()}
    tuning = [
        dict(method=k, **asdict(c), selected=int(c is choices[k]))
        for k, path in trajectories.items()
        for c in path
    ]
    scores = []
    for i, task in enumerate(splits["test"]):
        for method, fit in predictions(task.x, choices, mixture, notebook, coefficient):
            count, labels = partitions(fit)
            scores.append(
                {
                    "task": i,
                    "method": method,
                    "target_mse": mse(fit, task.y),
                    "latent_mse": mse(fit, task.latent) if mixture else None,
                    "ari": adjusted_rand_score(task.labels, labels),
                    "clusters": count,
                }
            )
    return scores, tuning


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(output, seeds, vowel, cache):
    if seeds < 1:
        raise ValueError("need at least one replicate")
    output.mkdir(parents=True, exist_ok=True)
    tables = {"scores": [], "tuning": []}
    scenarios = [*SCENARIOS, "vowel"] if vowel else list(SCENARIOS)
    for scenario in scenarios:
        mixture = SCENARIOS.get(scenario)
        notebook = Notebook((30, 2) if mixture else (33, 10))
        for seed in range(seeds if mixture else 1):
            if mixture:
                splits = generate(scenario, seed)
            else:
                splits = {
                    k: [Task(*t) for t in tasks]
                    for k, tasks in load_vowel(cache).items()
                }
            with threadpool_limits(limits=1):
                results = evaluate(splits, mixture, notebook)
            for table, rows in zip(tables.values(), results, strict=True):
                table.extend(dict(scenario=scenario, seed=seed, **row) for row in rows)
            print(f"{scenario} replicate {seed} complete", flush=True)
    for name, table in tables.items():
        write_csv(output / f"{name}.csv", table)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/study"))
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument(
        "--vowel", action="store_true", help="also include the UCI speaker split"
    )
    parser.add_argument("--cache", type=Path, default=Path("runs/data"))
    args = parser.parse_args()
    run(args.output, args.seeds, args.vowel, args.cache)


if __name__ == "__main__":
    main()
