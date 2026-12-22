"""Fast-trainer pieces: LR scale, prefetch determinism, packing."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fasttrain import (BatchPrefetcher, lr_scale_for_batch,
                       pack_sequences, thread_env, validate_batch)


def test_lr_scale_baseline_unchanged():
    for mode in ("sqrt", "linear", "none"):
        assert lr_scale_for_batch(8, mode=mode) == 1.0


def test_lr_scale_values():
    assert abs(lr_scale_for_batch(32, mode="sqrt") - 2.0) < 1e-9
    assert lr_scale_for_batch(32, mode="linear") == 4.0
    assert lr_scale_for_batch(64, mode="linear") == 4.0  # cap
    assert lr_scale_for_batch(64, mode="none") == 1.0
    assert abs(lr_scale_for_batch(16, mode="sqrt")
               - 2 ** 0.5) < 1e-9


def test_validate_batch():
    validate_batch(8, 128)
    validate_batch(32, 128)
    for bad in (7, 0, -2):
        try:
            validate_batch(bad, 128)
            raise AssertionError(bad)
        except ValueError:
            pass


def test_prefetch_deterministic():
    def make_factory():
        rng = np.random.default_rng(42)
        return lambda: (rng.integers(0, 771, (8, 128)),
                        rng.integers(0, 771, (8, 128)))
    inline = make_factory()
    expected = [inline() for _ in range(6)]
    with BatchPrefetcher(make_factory(), depth=2) as pf:
        got = [pf.next() for _ in range(6)]
    for (ei, et), (gi, gt) in zip(expected, got):
        assert np.array_equal(ei, gi) and np.array_equal(et, gt)
    # depth 0 = inline, same sequence
    pf = BatchPrefetcher(make_factory(), depth=0)
    assert np.array_equal(pf.next()[0], expected[0][0])


def test_prefetch_exception_delivered():
    def boom():
        raise RuntimeError("batch boom")
    with BatchPrefetcher(boom, depth=1) as pf:
        try:
            pf.next()
            raise AssertionError("should raise")
        except RuntimeError:
            pass


def test_pack_sequences_no_padding():
    docs = [np.arange(10), np.arange(100, 130), np.arange(7)]
    rows = pack_sequences(docs, seq=16, sep_id=999,
                          rng=np.random.default_rng(0), shuffle=False)
    assert rows.shape[1] == 17
    # 10+1 + 30+1 + 7+1 = 50 tokens -> 2 full rows, rest dropped
    assert rows.shape[0] == 2
    assert 999 in rows  # separator present


def test_thread_env():
    env = thread_env(4)
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert set(env.values()) == {"4"}


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL PASS")
