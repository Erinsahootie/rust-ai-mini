import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from bpe import BPE
from int8_pack import load_int8, pack_params, quantize_channel
from model2 import forward, init_params

CFG = dict(vocab=771, d=224, layers=2, heads=7, ctx=256, mlp=496,
           rope=1, tied=1, act="relu", rms=0)


def _bpe():
    # vocab must match cfg: 768 merges over the 97-symbol base + 3 FIM
    # specials are just ids; BPE(merges) pads tokens to 98+len(merges).
    # Use a tiny cfg instead for a self-contained roundtrip.
    return BPE([])


SMALL = dict(vocab=97, d=32, layers=2, heads=4, ctx=64, mlp=64,
             rope=1, tied=1, act="relu", rms=0)


def test_roundtrip_small_cfg():
    rng = np.random.default_rng(3)
    p = init_params(SMALL, rng)
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.int8.bin")
        errors = pack_params(p, SMALL, _bpe(), path)
        pq, cfg, _ = load_int8(path)
        assert cfg == SMALL
        assert sum(x.size for x in pq.values()) == \
            sum(x.size for x in p.values())
        for k, w in p.items():
            if w.ndim == 2:
                assert np.abs(pq[k] - w).max() <= errors[k] + 1e-6
            else:  # 1-D stays float32 exact
                assert np.allclose(pq[k], w.astype(np.float32))
        ids = rng.integers(0, SMALL["vocab"], (1, 32))
        la = forward({k: v.astype(np.float32) for k, v in p.items()},
                     SMALL, ids)[0][0, -1]
        lb = forward(pq, SMALL, ids)[0][0, -1]
        assert np.abs(la - lb).max() < 0.05


def test_corruption_refused():
    p = init_params(SMALL, np.random.default_rng(0))
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "m.int8.bin")
        pack_params(p, SMALL, _bpe(), path)
        raw = bytearray(open(path, "rb").read())
        raw[-10] ^= 0xFF  # flip a payload byte -> CRC must catch it
        open(path, "wb").write(bytes(raw))
        try:
            load_int8(path)
            raise AssertionError("corrupt pack loaded")
        except ValueError as e:
            assert "CRC" in str(e)
        # truncated
        pack_params(p, SMALL, _bpe(), path)
        open(path, "wb").write(open(path, "rb").read()[:-20])
        try:
            load_int8(path)
            raise AssertionError("truncated pack loaded")
        except ValueError:
            pass
        # wrong magic (e.g. fp32 TOKGPT02 handed to int8 loader)
        open(path, "wb").write(b"TOKGPT02" + b"\x00" * 64)
        try:
            load_int8(path)
            raise AssertionError("wrong-magic pack loaded")
        except ValueError:
            pass


def test_zero_channel_and_outlier():
    w = np.zeros((4, 3)); w[:, 1] = [0.1, -0.2, 0.05, 0.0]
    w[0, 2] = 10.0  # outlier column must not crush column 1
    q, scales, dq = quantize_channel(w, axis=1)
    assert scales[0] == 1.0 and (q[:, 0] == 0).all()
    assert np.abs(dq[:, 1] - w[:, 1]).max() < 0.01
    assert q.max() <= 127 and q.min() >= -127


def test_real_cfg_size_estimate():
    # exact 1M shape: payload = 2-D params int8 + scales + 1-D fp32
    p = init_params(CFG, np.random.default_rng(0))
    assert sum(x.size for x in p.values()) == 1024000
    n2d = sum(x.size for x in p.values() if x.ndim == 2)
    n1d = sum(x.size for x in p.values() if x.ndim == 1)
    nscales = sum(x.shape[0] if k == "tok_emb" else x.shape[1]
                  for k, x in p.items() if x.ndim == 2)
    payload = n2d + 4 * nscales + 4 * n1d
    assert 1_000_000 < payload < 1_100_000, payload


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
