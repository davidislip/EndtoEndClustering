import cvxpy as cp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from e2cluster.model import objective, predict


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("strength, decay", [(0.1, 1.0), (0.7, 0.4), (4, 0), (5, 2)])
def test_independent_reference(seed, strength, decay):
    x = np.random.default_rng(seed).normal(size=(8, 3))
    u = cp.Variable(x.shape)
    penalty = sum(
        strength * np.exp(-decay * np.linalg.norm(x[i] - x[j])) * cp.norm1(u[i] - u[j])
        for i in range(len(x))
        for j in range(i)
    )
    problem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(x - u) + penalty))
    problem.solve(
        solver="CLARABEL", tol_gap_abs=1e-10, tol_gap_rel=1e-10, tol_feas=1e-10
    )
    assert problem.status == cp.OPTIMAL
    fit = predict(x, strength, decay)
    assert_allclose(fit, u.value, atol=2e-6)
    assert_allclose(objective(x, fit, strength, decay), problem.value, atol=1e-8)


def test_partial_fusion():
    x = np.array([[0, 0], [0.2, 2]])
    assert_allclose(predict(x, 0.25, 0), [[0.1, 0.25], [0.1, 1.75]])
    assert_allclose(predict(x, 0, 1), x)
    assert_allclose(predict(x[:1], 1, 1), x[:1])


def test_cut_tolerance_ignores_common_offset():
    x = np.array([[0.0], [1.0]])
    offset = 1e12
    expected = predict(x, 0.1, 1)
    assert_allclose(
        predict(x + offset, 0.1, 1) - offset, expected, rtol=0, atol=np.spacing(offset)
    )


@pytest.mark.parametrize("seed", range(10))
def test_local_jacobian_and_symmetries(seed):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(11, 2))
    theta = np.log([0.45, 1.1])
    fit, jac = predict(x, *np.exp(theta), jacobian=True)
    assert_allclose(fit.mean(0), x.mean(0), atol=1e-12)
    perm = rng.permutation(len(x))
    assert_allclose(predict(x[perm] + 3, *np.exp(theta)), fit[perm] + 3, atol=1e-12)
    for k, step in enumerate(1e-5 * np.eye(2)):
        forward = predict(x, *np.exp(theta + step))
        backward = predict(x, *np.exp(theta - step))
        assert_allclose(jac[..., k], (forward - backward) / 2e-5, atol=1e-8)


@pytest.mark.parametrize(
    "x,a,b", [([], 1, 1), ([[np.nan]], 1, 1), ([[1]], -1, 1), ([[1]], 1, np.inf)]
)
def test_invalid_input(x, a, b):
    with pytest.raises(ValueError):
        predict(x, a, b)
