import numpy as np

from e2cluster import sensitivity


def test_simplex_budget(monkeypatch):
    evaluations = []

    def loss(pairs, strength, decay):
        evaluations.append((pairs, strength, decay))
        return (strength - 1.4) ** 2 + (decay - 0.6) ** 2

    monkeypatch.setattr(sensitivity, "risk", loss)
    path = sensitivity.simplex("train", "validation")
    assert [p.step for p in path] == [6, 12, 18, 24, 30, 36]
    assert [x[0] for x in evaluations] == ["train"] * 36 + ["validation"] * 6
    assert np.all(np.diff([p.validation_mse for p in path]) <= 0)
    assert path[-1].validation_mse < 1e-3
