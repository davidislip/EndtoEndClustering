import numpy as np
from numpy.testing import assert_allclose

from e2cluster.diagnostics import ROTATION
from e2cluster.isotropic import Isotropic


def test_euclidean_two_rows():
    x = np.array([[0.0, 0.0], [3.0, 4.0]])
    solve = Isotropic(x.shape)
    assert_allclose(solve(x, 1, 0), [[0.6, 0.8], [2.4, 3.2]], atol=1e-6)
    assert_allclose(solve(x, 4, 0), [[1.5, 2], [1.5, 2]], atol=1e-6)


def test_rotation_equivariance():
    x = np.random.default_rng(45).normal(size=(14, 2))
    solve = Isotropic(x.shape)
    fit = solve(x, 0.3, 1)
    assert_allclose(solve(x @ ROTATION, 0.3, 1) @ ROTATION.T, fit, atol=1e-5)
