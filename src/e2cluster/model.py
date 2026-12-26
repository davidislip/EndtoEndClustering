"""Squared-error convex clustering with complete-graph L1 fusion."""

from functools import lru_cache

import maxflow
import numpy as np
from scipy.spatial.distance import cdist


@lru_cache(maxsize=128)
def _edges(n):
    return np.triu_indices(n, 1)


def _fuse(values, weights):
    """Solve scalar graph total variation by recursive minimum cuts (Bach §9.1).

    At each node, test whether a constant fit satisfies the cut inequalities.
    If it fails, the cut separates high and low fitted values. Crossing edges
    now contribute linear terms, absorbed into the two children's observations.
    """
    fitted = np.empty_like(values)
    pending = [(np.arange(len(values)), values)]
    while pending:
        rows, z = pending.pop()
        n = len(rows)
        if n == 1:
            fitted[rows] = z
            continue
        level = z.mean()
        residual = z - level
        i, j = _edges(n)
        c = weights[rows[i], rows[j]]
        graph = maxflow.GraphFloat(n, len(i))
        nodes = graph.add_nodes(n)
        graph.add_edges(i, j, c, c)
        source = np.maximum(residual, 0)
        graph.add_grid_tedges(nodes, source, np.maximum(-residual, 0))
        flow = graph.maxflow()
        # Scale by the centered demand so a large common offset cannot hide
        # a genuine cut. A full cut may gain the residual summation error.
        tolerance = 1e-12 * max(1.0, np.abs(residual).sum()) + abs(residual.sum())
        if source.sum() - flow <= tolerance:
            fitted[rows] = level
            continue

        low = graph.get_grid_segments(nodes)
        high = ~low
        if not (low.any() and high.any()):
            raise ArithmeticError("Nontrivial cut expected")
        cross = weights[np.ix_(rows[high], rows[low])]
        pending.append((rows[high], z[high] - cross.sum(axis=1)))
        pending.append((rows[low], z[low] + cross.sum(axis=0)))
    return fitted


def predict(x, strength, decay, *, jacobian=False):
    """Return fitted rows and optionally d(fit)/d(log strength, log decay).

    The Jacobian has shape (n, d, 2). It assumes a locally stable partition
    in each coordinate. At a fusion threshold we use the fused-side derivative.
    """
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or not x.size or not np.isfinite(x).all():
        raise ValueError("x must be a nonempty finite matrix")
    if not np.isfinite([strength, decay]).all() or min(strength, decay) < 0:
        raise ValueError("strength and decay must be finite and nonnegative")
    if jacobian and min(strength, decay) == 0:
        raise ValueError("log derivatives require positive parameters")
    if strength == 0:
        return x.copy()

    distance = decay * cdist(x, x)
    weights = strength * np.exp(-distance)
    fit = np.column_stack([_fuse(column, weights) for column in x.T])
    if not jacobian:
        return fit

    # Sum stationarity over equal values to cancel all internal subgradients.
    # Differentiate the remaining signed boundary forces and average per block.
    differences = fit[:, None, :] - fit[None, :, :]
    force = weights[:, :, None] * np.sign(differences)
    change = np.stack((-force.sum(1), (force * distance[:, :, None]).sum(1)), axis=-1)
    equal = differences == 0
    derivative = np.einsum("ijk,jkp->ikp", equal, change) / equal.sum(1)[:, :, None]
    return fit, derivative


def objective(x, fit, strength, decay):
    """Evaluate the unnormalized inner objective, counting each edge once."""
    i, j = _edges(len(x))
    weights = strength * np.exp(-decay * np.linalg.norm(x[i] - x[j], axis=1))
    return 0.5 * np.square(x - fit).sum() + weights @ np.abs(fit[i] - fit[j]).sum(1)
