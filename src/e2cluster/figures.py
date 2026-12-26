"""Plots of paired comparisons and an illustrative held-out fit."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from .data import generate
from .model import predict

INK = "#17314B"
TEAL = "#00796E"
RUST = "#BE4F27"
GREY = "#637A90"


def paired_plot(scenarios, path, interval):
    fig, axes = plt.subplots(
        1, len(scenarios), figsize=(3.3 * len(scenarios), 3.5), squeeze=False
    )
    for ax, (name, panel) in zip(axes[0], scenarios.items(), strict=True):
        diff = panel["learned"][:, 0] - panel["grid"][:, 0]
        mean, _, lo, hi = interval(diff)
        ax.axvline(0, color=INK, linewidth=1, linestyle="--")
        ax.scatter(
            diff,
            np.linspace(0.12, 0.84, len(diff)),
            color=GREY,
            alpha=0.75,
            s=21,
            edgecolors="none",
        )
        color = TEAL if mean < 0 else RUST
        if lo is not None:
            ax.plot([lo, hi], [1, 1], lw=3, color=color)
        ax.scatter(mean, 1, marker="D", color=color, s=55)
        ax.text(
            0.5,
            1.08,
            f"{mean:+.4f}",
            ha="center",
            color=color,
            fontsize=12,
            transform=ax.transAxes,
        )
        ax.set_title(name.capitalize(), pad=36, color=INK, weight="bold")
        ax.set(yticks=[], ylim=(0, 1.13))
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.spines[["top", "left", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(GREY)
        ax.tick_params(colors=INK, labelsize=9)
    fig.supxlabel(
        "Target MSE difference   /   learned minus grid     ·     negative favors learning",
        color=INK,
        fontsize=11,
    )
    fig.tight_layout(w_pad=2)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def example_plot(directory):
    with (directory / "tuning.csv").open(encoding="utf8") as handle:
        choice = next(
            row
            for row in csv.DictReader(handle)
            if row["scenario"] == "original"
            and row["seed"] == "0"
            and row["method"] == "learned"
            and row["selected"] == "1"
        )
    task = generate("original", 0)["test"][0]
    fit = predict(task.x, float(choice["strength"]), float(choice["decay"]))
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharex=True, sharey=True)
    for ax, values, title in zip(
        axes,
        [task.x, fit, task.y],
        ["First observation", "Learned fit", "Second observation"],
        strict=True,
    ):
        if values is fit:
            ax.plot(
                *np.stack([task.x.T, fit.T], axis=1), color="#A9B7C4", lw=1, zorder=1
            )
            ax.scatter(*task.x.T, color="#A9B7C4", s=13)
        points, counts = np.unique(values, axis=0, return_counts=True)
        ax.scatter(
            *points.T,
            s=33 * counts,
            color=TEAL if values is fit else GREY,
            alpha=0.88,
            edgecolors="white",
            linewidths=0.7,
        )
        ax.scatter(
            *np.unique(task.latent, axis=0).T, color=RUST, marker="+", s=120, lw=2
        )
        ax.set_title(title, color=INK, weight="bold")
        ax.spines[:].set_visible(False)
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color="#E8EDF2")
        ax.tick_params(colors=GREY, length=0)
    fig.tight_layout()
    fig.savefig(directory / "example.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
