import numpy as np
import pytest

from e2cluster.report import METHODS, interval, summarize, units


def example(scenario="original"):
    speech = scenario == "vowel"
    return [
        {
            "scenario": scenario,
            "method": method,
            "seed": seed,
            "task": task,
            "target_mse": seed + task + (seed if method == "grid" else 0),
            "ari": 0,
            "clusters": 1,
            "latent_mse": "" if speech else 1,
        }
        for seed in range(1 if speech else 3)
        for task in range(7 if speech else 12)
        for method in METHODS
        if method != "oracle" or not speech
    ]


def test_paired_unit_is_fit():
    rows = example()[::-1]
    matrix = units(rows)
    np.testing.assert_allclose(matrix["learned"][:, 0], [5.5, 6.5, 7.5])
    summary = summarize({"original": matrix})
    delta = next(
        item
        for item in summary
        if item["method"] == "grid"
        and item["metric"] == "target_mse"
        and item["estimate"] == "learned_minus"
    )
    assert delta["n"] == 3
    assert delta["mean"] == -1
    assert delta["se"] == pytest.approx(1 / np.sqrt(3))
    assert delta["upper"] == pytest.approx(1.48413771)
    assert interval([2]) == (2, None, None, None)


def test_speech_uses_seven_speakers():
    rows = example("vowel")
    assert units(rows)["learned"].shape == (7, 3)
    for broken in (rows[:-1], rows + rows[:1], rows[len(METHODS) - 1 :]):
        with pytest.raises(ValueError):
            units(broken)
