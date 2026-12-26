"""Optional PyTorch reference implementation of the squared-loss model."""

import cvxpy as cp
import numpy as np
import torch
from cvxpylayers.torch import CvxpyLayer


class ClusteringLayer(torch.nn.Module):
    """Trainable CPU double-precision convex layer for a fixed input shape."""

    def __init__(self, rows, features):
        super().__init__()
        if rows < 2 or features < 1:
            raise ValueError("the layer requires at least two rows and one feature")
        self.shape = (rows, features)
        self.log_params = torch.nn.Parameter(torch.zeros(2, dtype=torch.float64))
        i, j = np.triu_indices(rows, 1)
        x = cp.Parameter(self.shape)
        weights = cp.Parameter(len(i), nonneg=True)
        fit = cp.Variable(self.shape)
        loss = 0.5 * cp.sum_squares(fit - x)
        fusion = weights @ cp.norm1(fit[i] - fit[j], axis=1)
        self.solve = CvxpyLayer(
            cp.Problem(cp.Minimize(loss + fusion)),
            parameters=[x, weights],
            variables=[fit],
        )

    def forward(self, x):
        if x.shape != self.shape or x.dtype != torch.float64 or x.device.type != "cpu":
            raise ValueError(f"expected a CPU float64 tensor with shape {self.shape}")
        strength, decay = self.log_params.exp()
        # torch.pdist follows the same upper-triangle ordering as triu_indices.
        weights = strength * torch.exp(-decay * torch.pdist(x))
        (fit,) = self.solve(x, weights, solver_args={"eps": 1e-8, "max_iters": 100_000})
        return fit
