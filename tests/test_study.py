from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from threadpoolctl import threadpool_limits

from e2cluster.benchmark import Notebook, evaluate, partitions
from e2cluster.data import SCENARIOS, generate
from e2cluster.training import loss_gradient, risk, shrinkage, smoother, tune


def test_split_streams_and_targets():
    first = generate("original", 5)
    second = generate("original", 5, sizes=(4, 2, 12))
    for split in first:
        assert_array_equal(first[split][0].x, second[split][0].x)
    assert len({tasks[0].x.tobytes() for tasks in first.values()}) == 3
    for task in first["test"]:
        assert_array_equal(task.latent, SCENARIOS["original"].centers[task.labels])
        assert not np.array_equal(task.x, task.y)


def test_outer_derivative():
    pairs = [task.pair for task in generate("overlap", 91)["train"][:3]]
    theta = np.array([0.3, -0.2])
    loss, grad = loss_gradient(pairs, theta)
    assert_allclose(loss, risk(pairs, *np.exp(theta)))
    for k, delta in enumerate(1e-5 * np.eye(2)):
        plus = risk(pairs, *np.exp(theta + delta))
        minus = risk(pairs, *np.exp(theta - delta))
        assert_allclose(grad[k], (plus - minus) / 2e-5, atol=1e-8)


def test_baselines_and_partitions():
    x = np.array([[0.0], [1.0], [2.0]])
    assert shrinkage([(x, x)]) == 1
    assert shrinkage([(x, 0.8 * x + 0.2)]) == pytest.approx(0.8)
    assert shrinkage([(x, -x)]) == 0
    assert_allclose(smoother(x, 0), 1)
    assert partitions(x)[0] == 3
    assert partitions(x * 9e-7)[0] == 1
    assert partitions(np.repeat(x, 2, axis=0))[0] == 3
    with pytest.raises(ValueError):
        tune([], [])


def test_holdout_has_no_selection_effect():
    scenario = "imbalanced"
    splits = generate(scenario, 77, (1, 1, 1))
    reference = Notebook((30, 2))
    with threadpool_limits(1):
        scores, tuning = evaluate(splits, SCENARIOS[scenario], reference)
        test = splits["test"][0]
        splits["test"] = [replace(test, y=test.y + 100, labels=np.zeros(30))]
        changed_scores, changed_tuning = evaluate(
            splits, SCENARIOS[scenario], reference
        )
    assert tuning == changed_tuning
    assert len(tuning) == 24
    assert sum(row["selected"] for row in tuning) == 4
    assert all(row["decay"] == 1 for row in tuning if row["method"] == "strength_only")
    assert len(scores) == 11
    for before, after in zip(scores, changed_scores, strict=True):
        assert before["target_mse"] < after["target_mse"]
        assert before["latent_mse"] == pytest.approx(after["latent_mse"])
