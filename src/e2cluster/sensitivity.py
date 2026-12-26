"""Exploratory adaptive, derivative-free search on the same benchmark splits."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from .benchmark import write_csv
from .data import generate
from .model import predict
from .report import interval
from .training import DECAYS, STRENGTHS, Candidate, mse, risk, select
from .vowel import load_vowel


def simplex(train, validation, *, loss=None):
    """Return the current training incumbent after every six evaluations."""
    if loss is None:
        loss = risk
    evaluations = []

    def objective(theta):
        strength, decay = np.exp(theta)
        value = loss(train, strength, decay)
        evaluations.append((value, strength, decay))
        return value

    minimize(
        objective,
        np.zeros(2),
        method="Nelder-Mead",
        bounds=np.log([[min(STRENGTHS), max(STRENGTHS)], [min(DECAYS), max(DECAYS)]]),
        options={
            "maxfev": 36,
            "initial_simplex": np.log([[1, 1], [2, 1], [1, 2]]),
            "xatol": 0,
            "fatol": 0,
        },
    )
    candidates = []
    for step in range(6, 37, 6):
        _, strength, decay = min(evaluations[:step], key=lambda row: row[0])
        candidates.append(
            Candidate(step, strength, decay, loss(validation, strength, decay))
        )
    return candidates


def compare(directory, cache):
    scores = defaultdict(dict)
    with (directory / "scores.csv").open(encoding="utf8") as handle:
        for row in csv.DictReader(handle):
            if row["method"] == "learned":
                scores[row["scenario"], int(row["seed"])][int(row["task"])] = float(
                    row["target_mse"]
                )
    results = []
    for (scenario, seed), panel in scores.items():
        if scenario == "vowel":
            pairs = {
                k: [(x, y) for x, y, _ in tasks]
                for k, tasks in load_vowel(cache).items()
            }
        else:
            pairs = {
                k: [task.pair for task in tasks]
                for k, tasks in generate(scenario, seed).items()
            }
        best = select(simplex(pairs["train"], pairs["validation"]))
        for task, (x, y) in enumerate(pairs["test"]):
            fit = predict(x, best.strength, best.decay)
            results.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "task": task,
                    "step": best.step,
                    "strength": best.strength,
                    "decay": best.decay,
                    "validation_mse": best.validation_mse,
                    "simplex_mse": mse(fit, y),
                    "learned_mse": panel[task],
                }
            )
    write_csv(directory / "sensitivity.csv", results)
    summarize(results)


def summarize(rows):
    panels = defaultdict(lambda: defaultdict(list))
    for row in rows:
        scenario = row["scenario"]
        unit = row["task"] if scenario == "vowel" else row["seed"]
        panels[scenario][unit].append(
            float(row["learned_mse"]) - float(row["simplex_mse"])
        )
    for name, panel in panels.items():
        mean, _, lo, hi = interval([np.mean(values) for values in panel.values()])
        print(
            f"{name} learned minus simplex {mean:+.6f}",
            (lo, hi) if lo is not None else "",
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/study"))
    parser.add_argument("--cache", type=Path, default=Path("runs/data"))
    args = parser.parse_args()
    compare(args.directory, args.cache)
