import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from phase2_sampler import (DOC_SEP, MID, PRE, SUF, MixedSampler,
                            fit_native_fim, load_strandset_jsonl,
                            strand_fim_row)

# toy encoder: one token per char, ids 1.. (0 unused, sep=96 real)
def enc(text):
    return [1 + (ord(c) % 90) for c in text]


def _jsonl(docs):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    return path


def _docs(n_train=40, n_held=5, doc_len=300):
    docs = []
    for i in range(n_train):
        docs.append(dict(kind="doc", split="train", sha256=f"t{i}",
                         code=(f"fn f{i}() {{ let x = {i}; }}" * 12)[:doc_len]))
    for i in range(n_held):
        docs.append(dict(kind="doc", split="held", sha256=f"h{i}",
                         code="fn held() { let y = 1; }" * 12))
    return docs


def _sampler(local_share=0.3, docs=None):
    strand = load_strandset_jsonl(_jsonl(docs or _docs()), enc)
    rng = np.random.default_rng(0)
    local = {"pluto": {"train": rng.integers(1, 90, 200000)},
             "rustos": {"train": rng.integers(1, 90, 200000)}}
    return MixedSampler(local, {"pluto": 0.3, "rustos": 0.7}, strand,
                        local_share=local_share), strand


def test_share_quota_exact_and_batch_shape():
    s, _ = _sampler()
    rng = np.random.default_rng(1)
    for _ in range(100):                      # 100 x batch32 = 3200 rows
        idx, tgt = s.make_batch(rng, 32, 128)
        assert idx.shape == tgt.shape == (32, 128)
    st = s.stats()
    assert st["rows_emitted"] == 3200
    assert st["local_rows"] == 960, st        # exactly 30%, no drift
    assert st["local_share_realized"] == 0.3
    # half L2R / half FIM overall
    fim = st["counts"]["local_fim"] + st["counts"]["strand_fim"]
    assert fim == 1600, st["counts"]


def test_held_never_trained_and_dup_refused():
    docs = _docs()
    strand = load_strandset_jsonl(_jsonl(docs), enc)
    assert strand.stats["held_docs"] == 5
    assert strand.stats["held_tokens"] > 0
    held_ids = set(strand.held_stream.tolist())
    # held text encodes to ids also present in train (toy encoder),
    # so check by construction instead: train stream length equals
    # train docs only
    expect = sum(len(enc(d["code"])) + 1 for d in docs
                 if d["split"] == "train")
    assert len(strand.train_stream) == expect
    dup = _docs(2, 0)
    dup[1]["sha256"] = dup[0]["sha256"]
    try:
        load_strandset_jsonl(_jsonl(dup), enc)
        raise AssertionError("duplicate sha accepted")
    except ValueError as e:
        assert "duplicate" in str(e)
    bad = _docs(1, 0); bad[0]["split"] = "test"
    try:
        load_strandset_jsonl(_jsonl(bad), enc)
        raise AssertionError("bad split accepted")
    except ValueError:
        pass


def test_strand_fim_middle_never_crosses_doc():
    # short docs (60 tokens < 125 span): middle must still be
    # sep-free and the PSM structure exact
    docs = _docs(60, 0, doc_len=60)
    strand = load_strandset_jsonl(_jsonl(docs), enc)
    rng = np.random.default_rng(3)
    for _ in range(200):
        row = strand_fim_row(strand.train_stream, rng, 128)
        assert row is not None and len(row) == 129
        assert row[0] == PRE and row[-1] == DOC_SEP
        suf_at = int(np.where(row == SUF)[0][0])
        mid_at = int(np.where(row == MID)[0][0])
        middle = row[mid_at + 1:-1]
        assert 12 <= len(middle) <= 43
        assert not (middle == DOC_SEP).any()
        # prefix+middle+suffix reassembles the drawn span
        span = np.concatenate([row[1:suf_at], middle,
                               row[suf_at + 1:mid_at]])
        assert len(span) == 125


def test_native_fim_fit_and_short_fallback():
    pre = np.arange(1, 101); suf = np.arange(101, 201)
    mid = np.arange(201, 241)
    row = fit_native_fim(pre, suf, mid, 128)
    assert row is not None and len(row) == 129
    mid_at = int(np.where(row == MID)[0][0])
    assert np.array_equal(row[mid_at + 1:-1], mid[:len(row) - mid_at - 2])
    assert fit_native_fim(pre[:5], suf[:5], mid[:5], 128) is None
    # short native triple joins the stream via the sampler
    docs = _docs(10, 0)
    docs.append(dict(kind="fim", split="train", sha256="fim1",
                     prefix="fn a() {", suffix="}", middle="let x = 1;"))
    s, strand = _sampler(docs=docs)
    before = len(strand.train_stream)
    rng = np.random.default_rng(2)
    s.make_batch(rng, 8, 128)
    assert strand.stats["native_fim_short_to_stream"] == 1
    assert len(strand.train_stream) > before


def test_real_sample100_loads_and_mixes():
    # the actual phase-2 sample: 82 train / 2 held docs
    from train_rust import FimBPE
    merges = [tuple(m) for m in
              json.load(open("tokenizer/rust_bpe768.json"))["merges"]]
    bpe = FimBPE(merges)
    strand = load_strandset_jsonl(
        "phase2_data/strandset_sample100.jsonl", bpe.encode)
    assert strand.stats["train_docs"] == 82
    assert strand.stats["held_docs"] == 2
    assert strand.stats["held_tokens"] > 0
    rng = np.random.default_rng(0)
    local = {"pluto": {"train": rng.integers(1, 700, 200000)}}
    s = MixedSampler(local, {"pluto": 1.0}, strand, local_share=0.3)
    for _ in range(25):
        idx, tgt = s.make_batch(rng, 32, 128)
        assert int(idx.max()) < 771
    st = s.stats()
    assert st["local_rows"] == 240            # 25*32*0.3 exact
    assert st["counts"].get("strand_fim_fallback_l2r", 0) == 0, st


def test_probe_only_repo_skipped_not_keyerror():
    # encode_all shape on the box: RustV is probe-only, no "train"
    # key. MixedSampler must skip it, not KeyError: 'train'.
    strand = load_strandset_jsonl(_jsonl(_docs()), enc)
    rng = np.random.default_rng(0)
    local = {"pluto": {"train": rng.integers(1, 90, 200000),
                       "held": rng.integers(1, 90, 5000)},
             "rustv": {"probe": rng.integers(1, 90, 5000)},
             "empty": {"train": np.array([], dtype=np.int64)},
             "none": {"train": None}}
    s = MixedSampler(local, {"pluto": 0.3}, strand, local_share=0.3)
    assert s.repos == ["pluto"], s.repos
    assert "rustv" not in s.arrays
    idx, tgt = s.make_batch(rng, 32, 128)
    assert idx.shape == tgt.shape == (32, 128)


def test_share_edges():
    s, _ = _sampler(local_share=1.0)
    rng = np.random.default_rng(0)
    s.make_batch(rng, 8, 128)
    assert s.stats()["strand_rows"] == 0
    s, _ = _sampler(local_share=0.0)
    s.make_batch(rng, 8, 128)
    assert s.stats()["local_rows"] == 0
    try:
        _sampler(local_share=1.5)
        raise AssertionError("bad share accepted")
    except ValueError:
        pass


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
