import numpy as np
import pytest

from e2cluster.model import predict
from e2cluster.training import loss_gradient

torch = pytest.importorskip("torch")
pytest.importorskip("cvxpylayers")
from e2cluster.layer import ClusteringLayer  # noqa: E402


@pytest.mark.parametrize("seed", [10, 11, 12])
def test_independent_implicit_gradient(seed):
    x, y = np.random.default_rng(seed).normal(size=(2, 7, 2))
    layer = ClusteringLayer(*x.shape)
    fit = layer(torch.from_numpy(x))
    loss = (fit - torch.from_numpy(y)).square().mean()
    loss.backward()
    _, expected = loss_gradient([(x, y)], np.zeros(2))
    np.testing.assert_allclose(fit.detach().numpy(), predict(x, 1, 1), atol=1e-6)
    np.testing.assert_allclose(layer.log_params.grad.numpy(), expected, atol=3e-5)
