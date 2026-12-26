"""Check the published tables independently of the simulation runner."""

import csv
from pathlib import Path

import numpy as np
import pytest

from e2cluster.data import generate
from e2cluster.model import predict
from e2cluster.report import METRICS, report

RESULTS = Path(__file__).resolve().parents[1] / "results"


def records(name):
    with (RESULTS / name).open(encoding="utf8") as handle:
        return list(csv.DictReader(handle))


def test_rebuild_report(tmp_path):
    for filename in ("scores.csv", "tuning.csv"):
        (tmp_path / filename).write_bytes((RESULTS / filename).read_bytes())
    report(tmp_path)
    assert (tmp_path / "README.md").read_text(encoding="utf8") == (
        RESULTS / "README.md"
    ).read_text(encoding="utf8")
    saved = records("summary.csv")
    with (tmp_path / "summary.csv").open(encoding="utf8") as handle:
        rebuilt = list(csv.DictReader(handle))
    for a, b in zip(saved, rebuilt, strict=True):
        for key in a:
            if key in {"mean", "lower", "upper", "se"}:
                assert float(a[key]) == pytest.approx(float(b[key]), abs=1e-12)
            else:
                assert a[key] == b[key]
    assert {row["metric"] for row in saved} == set(METRICS)


def test_selected_fit_reproduces_all_synthetic_test_losses():
    choices = {
        (row["scenario"], int(row["seed"])): row
        for row in records("tuning.csv")
        if row["selected"] == "1" and row["method"] == "learned"
    }
    assert len(choices) == 91
    scores = {
        (row["scenario"], int(row["seed"]), int(row["task"])): row
        for row in records("scores.csv")
        if row["method"] == "learned"
    }
    for (scenario, seed), choice in choices.items():
        if scenario == "vowel":
            continue
        for index, task in enumerate(generate(scenario, seed)["test"]):
            fit = predict(task.x, float(choice["strength"]), float(choice["decay"]))
            record = scores[scenario, seed, index]
            for field, target in [("target_mse", task.y), ("latent_mse", task.latent)]:
                assert np.mean((fit - target) ** 2) == pytest.approx(
                    float(record[field]), abs=1e-10
                )


def test_exploratory_comparisons_match_main_panel():
    def key(row):
        return row["scenario"], row["seed"], row["task"]

    reference = {
        key(row): float(row["target_mse"])
        for row in records("scores.csv")
        if row["method"] == "learned"
    }
    adaptive = records("sensitivity.csv")
    isotropic = records("isotropic.csv")
    assert len(reference) == len(adaptive) == len(isotropic) == 1087
    seen = set()
    for first, second in zip(adaptive, isotropic, strict=True):
        assert key(first) == key(second)
        seen.add(key(first))
        assert float(first["learned_mse"]) == reference[key(first)]
        assert float(first["simplex_mse"]) == float(second["l1_mse"])
        assert 0 <= float(second["max_gap_per_entry"]) <= 1e-7
        assert np.isfinite(float(second["l2_mse"]))
    assert seen == reference.keys()
