"""Paired frames of speech from the UCI Deterding vowel dataset."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen

import numpy as np

_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "undocumented/connectionist-bench/vowel/vowel-context.data"
)
_SHA256 = "1e5c40bdd0b6705c75586eb23f5d9c3078e9588f48bc5c2c98da219fe83fff29"
_SPEAKERS = {
    "train": (0, 1, 2, 4, 5, 6),
    "validation": (3, 7),
    "test": (8, 9, 10, 11, 12, 13, 14),
}


def _read_data(cache: Path) -> np.ndarray:
    path = cache / "vowel-context.data"
    cached = path.is_file()
    if cached:
        data = path.read_bytes()
    else:
        with urlopen(_URL, timeout=30) as response:
            data = response.read(100_000)
    if sha256(data).hexdigest() != _SHA256:
        source = path if cached else _URL
        raise ValueError(f"SHA-256 mismatch for {source}. See docs/vowel.md.")
    if not cached:
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    # The pinned file is ordered by speaker, frame and then vowel.
    return np.loadtxt(BytesIO(data)).reshape(15, 6, 11, 14)


def load_vowel(
    cache: Path,
) -> dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]:
    """Return one (input, target, labels) task per speaker. See docs/vowel.md.

    Each 33 x 10 input contains three frames of each of 11 vowels. Targets
    are aligned frames of the same utterance at a lag of three file positions
    within that vowel. Labels support evaluation only.
    """
    data = _read_data(cache)
    tasks = {}
    for split, speakers in _SPEAKERS.items():
        tasks[split] = []
        for speaker in speakers:
            frames = data[speaker].reshape(2, 33, 14)
            order = np.random.default_rng(speaker).permutation(33)
            x = frames[0, order, 3:13]
            y = frames[1, order, 3:13]
            labels = frames[0, order, 13].astype(int)
            tasks[split].append((x, y, labels))
    return tasks
