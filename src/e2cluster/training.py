"""Learn on aligned noisy views only. No labels, priors or test set enter selection."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax

from .model import predict

STRENGTHS = (0.0625, 0.25, 1.0, 4.0, 16.0, 64.0)
DECAYS = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)


def mse(fit, target):
    return np.square(fit - target).mean()


def smoother(x, decay):
    return softmax(-decay * cdist(x, x), axis=1) @ x


def shrinkage(train):
    """Least-squares coefficient for shrinking each task toward its input mean."""
    numerator = denominator = 0.0
    for x, y in train:
        centered = x - x.mean(axis=0)
        numerator += (centered * (y - x.mean(axis=0))).sum()
        denominator += np.square(centered).sum()
    return float(np.clip(numerator / denominator, 0, 1)) if denominator else 0.0


def risk(pairs, strength, decay):
    return np.mean([mse(predict(x, strength, decay), y) for x, y in pairs])


def loss_gradient(pairs, log_params):
    """Full-batch gradient, each independent dataset has equal weight."""
    loss = 0.0
    grad = np.zeros(2)
    for x, y in pairs:
        fitted, jac = predict(x, *np.exp(log_params), jacobian=True)
        loss += mse(fitted, y)
        grad += 2 * np.einsum("ij,ijk->k", fitted - y, jac) / y.size
    return loss / len(pairs), grad / len(pairs)


@dataclass(frozen=True)
class Candidate:
    step: int
    strength: float
    decay: float
    validation_mse: float


def adam(train, validation, *, learn_decay=True):
    """Return six validation checkpoints from 36 projected Adam updates."""
    theta = np.zeros(2)
    first = np.zeros(2)
    second = np.zeros(2)
    lo = np.log([min(STRENGTHS), min(DECAYS)])
    hi = np.log([max(STRENGTHS), max(DECAYS)])
    candidates = []
    for step in range(1, 37):
        _, grad = loss_gradient(train, theta)
        if not learn_decay:
            grad[1] = 0
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        update = (first / (1 - 0.9**step)) / (
            np.sqrt(second / (1 - 0.999**step)) + 1e-8
        )
        theta = np.clip(theta - 0.12 * update, lo, hi)
        if step % 6 == 0:
            params = np.exp(theta)
            candidates.append(Candidate(step, *params, risk(validation, *params)))
    return candidates


def grid(train, validation):
    """Within each decay select strength on training MSE, then validate."""
    candidates = []
    for step, decay in enumerate(DECAYS, 1):
        strength = min(STRENGTHS, key=lambda s: risk(train, s, decay))
        candidates.append(
            Candidate(step, strength, decay, risk(validation, strength, decay))
        )
    return candidates


def tune(train, validation):
    if not train or not validation:
        raise ValueError("training and validation both require paired datasets")
    trajectories = {
        "learned": adam(train, validation),
        "strength_only": adam(train, validation, learn_decay=False),
        "grid": grid(train, validation),
        "smoother": [
            Candidate(
                k,
                0,
                decay,
                np.mean([mse(smoother(x, decay), y) for x, y in validation]),
            )
            for k, decay in enumerate(DECAYS, 1)
        ],
    }
    return trajectories


def select(candidates):
    return min(candidates, key=lambda candidate: candidate.validation_mse)
