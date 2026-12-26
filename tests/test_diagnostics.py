import csv
from pathlib import Path

import numpy as np

from e2cluster.diagnostics import ROTATION, diagnostics


def test_frozen_weight_checks():
    directory = Path(__file__).resolve().parents[1] / "results"
    np.testing.assert_allclose(ROTATION @ ROTATION.T, np.eye(2), atol=1e-15)
    rows = diagnostics(directory)
    with (directory / "diagnostics.csv").open(encoding="utf8") as handle:
        for stored, replay in zip(csv.DictReader(handle), rows, strict=True):
            assert stored["scenario"] == replay["scenario"]
            for metric in ("rotated", "transfer", "learned", "kmeans"):
                np.testing.assert_allclose(
                    float(stored[metric]), replay[metric], atol=1e-10
                )
            if replay["scenario"] == "original":
                np.testing.assert_allclose(replay["transfer"], replay["learned"])
