"""Summarize the paired benchmark by independent fit or held-out speaker."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from .benchmark import write_csv
from .figures import example_plot, paired_plot

METHODS = {
    "learned": "Learned",
    "grid": "Grid",
    "strength_only": "Strength only",
    "fixed": "Fixed",
    "notebook": "Notebook",
    "smoother": "Smoother",
    "shrinkage": "Shrinkage",
    "kmeans": "K-means (known K)",
    "copy": "Copy",
    "pooled": "Pooled",
    "oracle": "Oracle",
}
METRICS = ("target_mse", "ari", "clusters", "latent_mse")


def units(rows):
    """Assemble method matrices with aligned units. Reject incomplete panels."""
    tasks = defaultdict(dict)
    for row in rows:
        key = (int(row["seed"]), int(row["task"]))
        method = row["method"]
        if method in tasks[key]:
            raise ValueError(f"Duplicate result for {key} {method}")
        tasks[key][method] = row
    vowel = rows[0]["scenario"] == "vowel"
    metrics = METRICS[:-1] if vowel else METRICS
    methods = [m for m in METHODS if m != "oracle" or not vowel]
    seeds = sorted({seed for seed, _ in tasks})
    expected = {(seed, i) for seed in seeds for i in range(7 if vowel else 12)}
    if tasks.keys() != expected or (vowel and seeds != [0]):
        raise ValueError("Missing or unexpected test task")
    if any(set(panel) != set(methods) for panel in tasks.values()):
        raise ValueError("Incomplete method panel")
    result = {}
    for method in methods:
        raw = np.array(
            [[tasks[key][method][m] for m in metrics] for key in sorted(tasks)],
            dtype=float,
        )
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite score")
        result[method] = raw if vowel else raw.reshape(len(seeds), 12, -1).mean(1)
    return result


def interval(values):
    mean = np.mean(values)
    if len(values) < 2:
        return mean, None, None, None
    se = np.std(values, ddof=1) / np.sqrt(len(values))
    width = t.ppf(0.975, len(values) - 1) * se
    return mean, se, mean - width, mean + width


def summarize(scenarios):
    summary = []
    for scenario, data in scenarios.items():
        for method, matrix in data.items():
            for kind, results in [
                ("mean", matrix),
                ("learned_minus", data["learned"] - matrix),
            ]:
                if kind == "learned_minus" and method == "learned":
                    continue
                for metric, values in zip(METRICS, results.T, strict=False):
                    mean, se, lo, hi = interval(values)
                    summary.append(
                        {
                            "scenario": scenario,
                            "method": method,
                            "metric": metric,
                            "estimate": kind,
                            "n": len(values),
                            "mean": mean,
                            "se": se,
                            "lower": lo,
                            "upper": hi,
                        }
                    )
    return summary


def tables(scenarios):
    lines = [
        "# Held-out results",
        "",
        (
            "Each row averages over the same test datasets. Δ is learned minus the row method "
            "in target MSE. Negative values favor learning. Intervals are pointwise 95% "
            "paired t intervals. Lower MSE and higher adjusted Rand index (ARI) are better."
        ),
        "",
        (
            "See the [protocol](../docs/protocol.md) for details. The [summary](summary.csv) "
            "includes standard errors and intervals for all metrics."
        ),
    ]
    for scenario, data in scenarios.items():
        count = len(data["learned"])
        unit = "test speakers" if scenario == "vowel" else "independent fits"
        lines.extend(
            [
                "",
                f"## {scenario.capitalize()} · {count} {unit}",
                "",
                "| Method | Target MSE | Latent MSE | ARI | Clusters | Δ [95% CI] |",
                "|:---|---:|---:|---:|---:|---:|",
            ]
        )
        for method, matrix in data.items():
            means = matrix.mean(0)
            latent = f"{means[3]:.4f}" if len(means) == 4 else "—"
            diff, _, lo, hi = interval(data["learned"][:, 0] - matrix[:, 0])
            paired = "—" if method == "learned" else f"{diff:+.4f}"
            if method != "learned" and lo is not None:
                paired += f" [{lo:+.4f}, {hi:+.4f}]"
            lines.append(
                f"| {METHODS[method]} | {means[0]:.4f} | {latent} | {means[1]:.3f} | {means[2]:.1f} | {paired} |"
            )
    return "\n".join(lines) + "\n"


def report(directory):
    rows = defaultdict(list)
    with (directory / "scores.csv").open(encoding="utf8") as handle:
        for row in csv.DictReader(handle):
            rows[row["scenario"]].append(row)
    scenarios = {scenario: units(panel) for scenario, panel in rows.items()}
    write_csv(directory / "summary.csv", summarize(scenarios))
    paired_plot(scenarios, directory / "paired.png", interval)
    if "original" in scenarios:
        example_plot(directory)
    (directory / "README.md").write_text(
        tables(scenarios), encoding="utf8", newline="\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=Path("runs/study"))
    report(parser.parse_args().directory)


if __name__ == "__main__":
    main()
