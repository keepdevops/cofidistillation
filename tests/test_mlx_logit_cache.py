"""The teacher-logit disk cache: a hit returns exactly what was saved, any input change is a miss, a bad entry is
logged and recomputed, an unwritable cache never aborts a run."""
from __future__ import annotations

import logging

import numpy as np

from distill.compute.training.backends import mlx_logit_cache as lc


def _data(n=3, t=4, k=5, seed=0):
    r = np.random.default_rng(seed)
    return (r.standard_normal((n, t, k)).astype(np.float16), r.integers(0, 100, (n, t, k)).astype(np.int32))


def test_round_trip_is_exact(tmp_path):
    v, i = _data()
    lc.save(tmp_path, "k1", v, i)
    got = lc.load(tmp_path, "k1", 3, 4, 5)
    assert got is not None and np.array_equal(got[0], v) and np.array_equal(got[1], i)
    assert got[0].dtype == np.float16 and got[1].dtype == np.int32


def test_miss_when_absent(tmp_path):
    assert lc.load(tmp_path, "nope", 3, 4, 5) is None


def test_key_changes_with_every_input(tmp_path):
    ids = np.arange(12, dtype=np.int32).reshape(3, 4)
    base = lc.cache_key("fp", ids, 50)
    assert lc.cache_key("fp", ids.copy(), 50) == base                 # same inputs, same key
    assert lc.cache_key("fp2", ids, 50) != base                       # different teacher
    assert lc.cache_key("fp", ids, 49) != base                        # different K
    changed = ids.copy(); changed[0, 0] += 1
    assert lc.cache_key("fp", changed, 50) != base                    # different token ids
    assert lc.cache_key("fp", ids.reshape(4, 3), 50) != base          # different shape, same bytes


def test_teacher_fingerprint_follows_the_weight_files(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "model.safetensors").write_bytes(b"a" * 10)
    first = lc.teacher_fingerprint(tmp_path)
    assert lc.teacher_fingerprint(tmp_path) == first
    (tmp_path / "model.safetensors").write_bytes(b"b" * 11)          # weights replaced
    assert lc.teacher_fingerprint(tmp_path) != first


def test_corrupt_entry_is_logged_and_ignored(tmp_path, caplog):
    (tmp_path / "bad.npz").write_bytes(b"not an npz")
    with caplog.at_level(logging.WARNING):
        assert lc.load(tmp_path, "bad", 3, 4, 5) is None
    assert "unusable, recomputing" in caplog.text


def test_wrong_shape_entry_is_not_trusted(tmp_path, caplog):
    v, i = _data(n=3)
    lc.save(tmp_path, "k", v, i)
    with caplog.at_level(logging.WARNING):
        assert lc.load(tmp_path, "k", 4, 4, 5) is None               # asked for 4 samples, entry has 3
    assert "unusable, recomputing" in caplog.text


def test_unwritable_cache_warns_and_leaves_no_partial_file(tmp_path, caplog):
    blocker = tmp_path / "file"
    blocker.write_text("x")                                           # a file where the cache directory should be
    v, i = _data()
    with caplog.at_level(logging.WARNING):
        lc.save(blocker / "sub", "k", v, i)                           # must not raise
    assert "could not write teacher logit cache" in caplog.text
    assert not list(tmp_path.glob("**/*.tmp.npz"))
