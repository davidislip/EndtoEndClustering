"""Exploratory checks with frozen weights, without additional tuning."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from .benchmark import write_csv
from .data import generate
from .model import predict
from .report import interval
from .training import mse

ROTATION = np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2)


def diagnostics(directory):
    with (directory / "tuning.csv").open(encoding="utf8") as handle:
        choices = {
            (row["scenario"], int(row["seed"])): (
                float(row["strength"]),
                float(row["decay"]),
            )
            for row in csv.DictReader(handle)
            if row["method"] == "learned"
            and row["selected"] == "1"
            and row["scenario"] != "vowel"
        }
    with (directory / "scores.csv").open(encoding="utf8") as handle:
        scores = {
            (row["scenario"], int(row["seed"]), int(row["task"]), row["method"]): float(
                row["target_mse"]
            )
            for row in csv.DictReader(handle)
        }
    rows = []
    for (scenario, seed), params in choices.items():
        for index, task in enumerate(generate(scenario, seed)["test"]):
            rotated = predict(task.x @ ROTATION, *params) @ ROTATION.T
            transferred = predict(task.x, *choices["original", seed])
            rows.append(
                {
                    "scenario": scenario,
                    "seed": seed,
                    "task": index,
                    "present_classes": len(np.unique(task.labels)),
                    "learned": scores[scenario, seed, index, "learned"],
                    "kmeans": scores[scenario, seed, index, "kmeans"],
                    "rotated": mse(rotated, task.y),
                    "transfer": mse(transferred, task.y),
                }
            )
    return rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenario"]].append(row)
    for name, group in groups.items():
        for comparison in ("rotated", "transfer"):
            pairs = defaultdict(list)
            for row in group:
                pairs[row["seed"]].append(row[comparison] - row["learned"])
            mean, _, lo, hi = interval([np.mean(vals) for vals in pairs.values()])
            print(name, comparison, "minus learned", mean, lo, hi)
    for count in sorted({row["present_classes"] for row in groups["imbalanced"]}):
        subset = [
            row for row in groups["imbalanced"] if row["present_classes"] == count
        ]
        print(
            count,
            "classes",
            len(subset),
            "datasets",
            {
                method: np.mean([row[method] for row in subset])
                for method in ("learned", "kmeans")
            },
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/study"))
    args = parser.parse_args()
    rows = diagnostics(args.directory)
    write_csv(args.directory / "diagnostics.csv", rows)
    summarize(rows)
