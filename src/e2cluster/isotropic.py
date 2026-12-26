"""Compare L2 and L1 fusion under the same derivative-free tuning procedure."""

import argparse
import csv
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cvxpy as cp
import numpy as np
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from .benchmark import write_csv
from .data import generate
from .report import interval
from .sensitivity import simplex
from .training import mse, select
from .vowel import load_vowel


class Isotropic:
    """Fit complete-graph convex clustering with Euclidean fusion."""

    def __init__(self, shape):
        i, j = np.triu_indices(shape[0], 1)
        self.x = cp.Parameter(shape)
        self.weights = cp.Parameter(len(i), nonneg=True)
        self.u = cp.Variable(shape)
        self.edges = i, j
        lengths = cp.Variable(len(i))
        self.cone = cp.SOC(lengths, self.u[i] - self.u[j], axis=1)
        self.problem = cp.Problem(
            cp.Minimize(0.5 * cp.sum_squares(self.u - self.x) + self.weights @ lengths),
            [self.cone],
        )
        self.max_gap = 0.0

    def gap(self):
        """Primal minus dual objective per entry using feasible edge forces."""
        i, j = self.edges
        u, x, c = self.u.value, self.x.value, self.weights.value
        force = -self.cone.dual_value[1]
        force *= np.minimum(1, c / np.maximum(np.linalg.norm(force, axis=1), 1e-30))[
            :, None
        ]
        residual = u - x
        np.add.at(residual, i, force)
        np.add.at(residual, j, -force)
        diff = u[i] - u[j]
        slack = c @ np.linalg.norm(diff, axis=1) - (diff * force).sum()
        return (0.5 * np.square(residual).sum() + slack) / x.size

    def __call__(self, x, strength, decay):
        self.x.value = x
        self.weights.value = strength * np.exp(-decay * pdist(x))
        for options in (
            {"solver": "CLARABEL", "max_threads": 1},
            {"solver": "SCS", "eps": 1e-9, "max_iters": 200000},
        ):
            try:
                with warnings.catch_warnings():
                    # Check a quantitative certificate even for "optimal_inaccurate".
                    warnings.filterwarnings(
                        "ignore", message="Solution may be inaccurate"
                    )
                    self.problem.solve(warm_start=False, **options)
            except cp.SolverError:
                continue
            if self.problem.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                gap = self.gap()
                if -1e-12 <= gap <= 1e-7:
                    self.max_gap = max(gap, self.max_gap)
                    return self.u.value
        raise ArithmeticError("Could not certify Euclidean fusion solution")

    def risk(self, pairs, strength, decay):
        return np.mean([mse(self(x, strength, decay), y) for x, y in pairs])


def evaluate(job):
    scenario, seed, cache = job
    if scenario == "vowel":
        splits = {
            k: [(x, y) for x, y, _ in tasks] for k, tasks in load_vowel(cache).items()
        }
    else:
        splits = {
            k: [task.pair for task in tasks]
            for k, tasks in generate(scenario, seed).items()
        }
    with threadpool_limits(1):
        model = Isotropic(splits["train"][0][0].shape)
        best = select(simplex(splits["train"], splits["validation"], loss=model.risk))
        rows = [
            {
                "scenario": scenario,
                "seed": seed,
                "task": index,
                "step": best.step,
                "strength": best.strength,
                "decay": best.decay,
                "validation_mse": best.validation_mse,
                "l2_mse": mse(model(x, best.strength, best.decay), y),
            }
            for index, (x, y) in enumerate(splits["test"])
        ]
        for row in rows:
            row["max_gap_per_entry"] = model.max_gap
        return rows


def compare(directory, cache, workers):
    with (directory / "sensitivity.csv").open(encoding="utf8") as handle:
        reference = {
            (r["scenario"], int(r["seed"]), int(r["task"])): float(r["simplex_mse"])
            for r in csv.DictReader(handle)
        }
    jobs = list(dict.fromkeys((name, seed, cache) for name, seed, _ in reference))
    rows = []
    differences = defaultdict(lambda: defaultdict(list))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for panel in pool.map(evaluate, jobs):
            for row in panel:
                name, seed, index = row["scenario"], row["seed"], row["task"]
                row["l1_mse"] = reference[name, seed, index]
                unit = index if name == "vowel" else seed
                differences[name][unit].append(row["l2_mse"] - row["l1_mse"])
                rows.append(row)
            print(f"{name} replicate {seed} complete", flush=True)
    write_csv(directory / "isotropic.csv", rows)
    for scenario, units in differences.items():
        mean, _, lo, hi = interval([np.mean(values) for values in units.values()])
        print(scenario, "L2 minus L1", mean, lo, hi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/study"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache", type=Path, default=Path("runs/data"))
    args = parser.parse_args()
    compare(args.directory, args.cache, args.workers)
