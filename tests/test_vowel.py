from hashlib import sha256
from io import BytesIO

import numpy as np
import pytest

from e2cluster import vowel


def test_vowel_pairing_and_cache(tmp_path, monkeypatch):
    # Encode each source row in its acoustic features to test alignment.
    speaker, _, label = np.indices((15, 6, 11)).reshape(3, -1)
    features = np.arange(990)[:, None] * 10 + np.arange(10)
    table = np.column_stack((speaker >= 8, speaker, speaker % 2, features, label))
    buffer = BytesIO()
    np.savetxt(buffer, table, fmt="%d")
    raw = buffer.getvalue()
    monkeypatch.setattr(vowel, "_SHA256", sha256(raw).hexdigest())
    monkeypatch.setattr(vowel, "urlopen", lambda url, timeout: BytesIO(raw))
    cache = tmp_path / "data"
    tasks = vowel.load_vowel(cache)
    assert (cache / "vowel-context.data").read_bytes() == raw
    monkeypatch.setattr(vowel, "urlopen", lambda *a, **kw: pytest.fail("cache miss"))
    repeated = vowel.load_vowel(cache)
    expected = {
        "train": [0, 1, 2, 4, 5, 6],
        "validation": [3, 7],
        "test": list(range(8, 15)),
    }
    assert tasks.keys() == expected.keys()
    for split, ids in expected.items():
        assert len(tasks[split]) == len(ids)
        for i, speaker_id in enumerate(ids):
            x, y, labels = tasks[split][i]
            for first, second in zip(tasks[split][i], repeated[split][i], strict=True):
                np.testing.assert_array_equal(first, second)
            sources = (x[:, 0] // 10).astype(int)
            np.testing.assert_array_equal(
                np.sort(sources), speaker_id * 66 + np.arange(33)
            )
            assert not np.array_equal(sources, np.sort(sources))
            np.testing.assert_array_equal(x, features[sources])
            np.testing.assert_array_equal(y, features[sources + 33])
            np.testing.assert_array_equal(labels, label[sources])
            assert np.issubdtype(labels.dtype, np.integer)


def test_vowel_rejects_corrupt_bytes(tmp_path, monkeypatch):
    path = tmp_path / "vowel-context.data"
    monkeypatch.setattr(vowel, "urlopen", lambda url, timeout: BytesIO(b"bad download"))
    with pytest.raises(ValueError, match="SHA-256"):
        vowel.load_vowel(tmp_path)
    assert not path.exists()
    path.write_bytes(b"bad cache")
    with pytest.raises(ValueError, match="SHA-256"):
        vowel.load_vowel(tmp_path)
    assert path.read_bytes() == b"bad cache"
