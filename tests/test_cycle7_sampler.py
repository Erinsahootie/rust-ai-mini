"""Round S: rust cycle7 row-mix + middle-only loss (no training).

Legacy path must stay (idx,tgt) half-L2R/half-PSM; cycle7 is
L2R2/SPM5/PSM1 per 8 (8/20/4 per 32), middle 12-43, weights
only on middle+doc-sep targets x2.0, L2R weight 1.
"""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from phase2_sampler import (DOC_SEP, MID, PRE, SUF, MixedSampler,
                            fim_row_and_weights, load_strandset_jsonl,
                            middle_only_weights, row_kinds,
                            sample_block_span)
from model2 import backward, forward, init_params


def enc(text):
    return [1 + (ord(c) % 90) for c in text]


def _sampler(row_mix, tokens=None, local_share=0.3):
    docs = [dict(kind="doc", split="train", sha256=f"t{i}",
                 code=(f"fn f{i}() {{ let x = {i}; }}\n" * 30))
            for i in range(40)]
    docs += [dict(kind="fim", split="train", sha256="fim1",
                  prefix="fn g() {\n" * 20, suffix="}\n" * 40,
                  middle="let y = 2;\n" * 5)]
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    strand = load_strandset_jsonl(path, enc)
    rng = np.random.default_rng(0)
    local = {"pluto": {"train": rng.integers(1, 90, 200000)}}
    return MixedSampler(local, {"pluto": 1.0}, strand,
                        local_share=local_share, row_mix=row_mix,
                        tokens=tokens)


def _kind_of(row):
    if row[0] == PRE:
        return "psm"
    if row[0] == SUF:
        return "spm"
    return "l2r"


def test_row_kinds_exact_and_refusals():
    assert row_kinds(8, "cycle7") == (
        ["l2r"] * 2 + ["spm"] * 5 + ["psm"])
    k32 = row_kinds(32, "cycle7")
    assert (k32.count("l2r"), k32.count("spm"),
            k32.count("psm")) == (8, 20, 4)
    assert row_kinds(8) == ["l2r"] * 4 + ["psm"] * 4
    for bad in [(6, "cycle7"), (7, "legacy"), (8, "nope")]:
        try:
            row_kinds(*bad)
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass


def test_cycle7_mixed_batch_kinds_weights_seq256():
    s = _sampler("cycle7")
    rng = np.random.default_rng(1)
    for seq in (128, 256):
        idx, tgt, w = s.make_batch(rng, 8, seq)
        assert idx.shape == tgt.shape == w.shape == (8, seq)
        rows = np.concatenate([idx, tgt[:, -1:]], axis=1)
        assert [_kind_of(r) for r in rows] == row_kinds(8, "cycle7")
        for kind, row, wi in zip(row_kinds(8, "cycle7"), rows, w):
            if kind == "l2r":
                assert (wi == 1.0).all()
            else:
                nz = np.where(wi > 0)[0]
                # contiguous tail: middle (12-43) + doc-sep, x2.0
                assert (wi[nz] == 2.0).all()
                assert nz[-1] == seq - 1
                assert nz[0] == seq - len(nz)
                assert 13 <= len(nz) <= 44
                assert row[-1] == DOC_SEP
                mid_at = int(np.where(row == MID)[0][0])
                assert len(row) - mid_at - 2 == len(nz) - 1
                # format order exact
                first, second = (SUF, PRE) if kind == "spm" else (PRE, SUF)
                assert row[0] == first
                assert second in row[1:mid_at]
    st = s.stats()
    assert st["row_mix"] == "cycle7" and st["middle_weight"] == 2.0
    assert st["counts"]["local_spm"] + st["counts"]["strand_spm"] == 10


def test_legacy_batch_unchanged_shape():
    s = _sampler("legacy")
    out = s.make_batch(np.random.default_rng(2), 8, 128)
    assert len(out) == 2
    idx, tgt = out
    rows = np.concatenate([idx, tgt[:, -1:]], axis=1)
    assert [_kind_of(r) for r in rows] == ["l2r"] * 4 + ["psm"] * 4


def test_local_make_batch_cycle7_and_legacy():
    from train_rust import make_batch
    rng0 = np.random.default_rng(3)
    arrays = {"a": {"train": rng0.integers(1, 90, 200000)}}
    probs = np.array([1.0])
    out = make_batch(arrays, ["a"], probs,
                     np.random.default_rng(4), 8, 128)
    assert len(out) == 2 and out[0].shape == (8, 128)
    idx, tgt, w = make_batch(arrays, ["a"], probs,
                             np.random.default_rng(4), 32, 256,
                             row_mix="cycle7")
    assert idx.shape == w.shape == (32, 256)
    rows = np.concatenate([idx, tgt[:, -1:]], axis=1)
    assert [_kind_of(r) for r in rows] == row_kinds(32, "cycle7")
    # loss mass: L2R 8x256 + FIM middles ~28avg x2 x24 rows
    assert 8 * 256 < w.sum() < 8 * 256 + 24 * 44 * 2


def test_block_span_tier_and_middle_bounds():
    # pieces: newline-indent, code, braces -- block middle exists
    tokens = ["\n    ", "let x = 1;", "{", "}", "fn f() ", "y();"]
    line = [4, 2, 0, 1, 0, 5, 0, 3, 0]     # fn f() { \n let.. \n y(); \n }
    span = np.array(line * 30)[:253]
    tiers = set()
    for seed in range(30):
        pre, mid, tier = sample_block_span(
            span, tokens, np.random.default_rng(seed))
        tiers.add(tier)
        assert 12 <= mid <= 43 and pre >= 20
        assert len(span) - pre - mid >= 20
    assert "block" in tiers or "line" in tiers, tiers
    row, w, tier = fim_row_and_weights(
        span, np.random.default_rng(0), 256, fmt="spm", tokens=tokens)
    assert row[0] == SUF and len(row) == 257
    assert w.sum() == 2.0 * (int((w > 0).sum()))


def test_middle_only_weights_refusals():
    assert middle_only_weights(128, 12).sum() == 26.0
    for args in [(128, 0), (128, 128), (128, 12, 0.0)]:
        try:
            middle_only_weights(*args)
            raise AssertionError(f"{args} accepted")
        except ValueError:
            pass


def test_model2_loss_weights_math():
    cfg = dict(vocab=32, d=16, layers=1, heads=2, ctx=16, mlp=24,
               rope=1, tied=1, act="relu", rms=0)
    rng = np.random.default_rng(5)
    p = {k: x.astype(np.float64)
         for k, x in init_params(cfg, rng).items()}
    idx = rng.integers(0, 32, (2, 8))
    tgt = rng.integers(0, 32, (2, 8))
    plain, cache = forward(p, cfg, idx, tgt)
    ones, _ = forward(p, cfg, idx, tgt,
                      loss_weights=np.ones((2, 8)))
    assert abs(float(plain) - float(ones)) < 1e-12
    # zeroing row 1 == loss on row 0 alone; grad row1-free check
    w = np.zeros((2, 8)); w[0] = 1.0
    only0, cache0 = forward(p, cfg, idx, tgt, loss_weights=w)
    solo, _ = forward(p, cfg, idx[:1], tgt[:1])
    assert abs(float(only0) - float(solo)) < 1e-12
    g = backward(p, cfg, idx, tgt, cache0, loss_weights=w)
    assert all(np.isfinite(x).all() for x in g.values())
    # finite-difference one embedding entry under weighted loss
    key, ij = "tok_emb", (3, 2)
    eps = 1e-6
    orig = p[key][ij]
    p[key][ij] = orig + eps
    lp, _ = forward(p, cfg, idx, tgt, loss_weights=w)
    p[key][ij] = orig - eps
    lm, _ = forward(p, cfg, idx, tgt, loss_weights=w)
    p[key][ij] = orig
    fd = (float(lp) - float(lm)) / (2 * eps)
    assert abs(fd - g[key][ij]) < 1e-5, (fd, g[key][ij])
    for bad in [np.zeros((2, 8)), np.ones((3, 8)),
                -np.ones((2, 8))]:
        try:
            forward(p, cfg, idx, tgt, loss_weights=bad)
            raise AssertionError("bad weights accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
