"""Independent paired-view tasks. Labels and latent means are evaluation only."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import softmax


@dataclass(frozen=True)
class Task:
    x: np.ndarray
    y: np.ndarray
    labels: np.ndarray
    latent: np.ndarray | None = None

    @property
    def pair(self):
        return self.x, self.y


@dataclass(frozen=True)
class Mixture:
    sigma: float
    probabilities: tuple[float, float, float] = (0.33, 0.33, 0.34)

    @property
    def centers(self):
        return np.array([[2.0, 2.0], [-2.0, -2.0], [5.0, -1.0]])

    def sample(self, rng):
        labels = rng.choice(3, 30, p=self.probabilities)
        latent = self.centers[labels]
        x, y = latent + rng.normal(scale=self.sigma, size=(2, *latent.shape))
        return Task(x, y, labels, latent)

    def posterior(self, x):
        """Simulator-only posterior mean under known mixture parameters."""
        logp = np.log(self.probabilities) - cdist(x, self.centers, "sqeuclidean") / (
            2 * self.sigma**2
        )
        return softmax(logp, axis=1) @ self.centers


SCENARIOS = {
    "original": Mixture(0.7),
    "overlap": Mixture(1.5),
    "imbalanced": Mixture(0.7, (0.80, 0.15, 0.05)),
}


def generate(scenario, seed, sizes=(16, 8, 12)):
    """Separate streams keep the holdout fixed when training size changes."""
    streams = np.random.SeedSequence([seed, list(SCENARIOS).index(scenario)]).spawn(3)
    splits = {}
    for name, size, stream in zip(
        ("train", "validation", "test"), sizes, streams, strict=True
    ):
        rng = np.random.default_rng(stream)
        splits[name] = [SCENARIOS[scenario].sample(rng) for _ in range(size)]
    return splits
