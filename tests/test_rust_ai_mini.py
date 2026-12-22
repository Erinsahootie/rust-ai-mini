import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from corpus import PLUTO_SHARE_CAP, build_manifest, scan
from train_rust import (BPE_VOCAB, CFG, DOC_SEP, FIM_SPAN, MID, PRE, SUF,
                        TARGET, FimBPE, fim_sequence)
from model2 import init_params


def test_manifest_counts_and_split():
    m = build_manifest()
    # scope report: 665 unique .rs, 26,558,893 chars, 1 exact dupe
    assert m["unique_files"] == 665
    assert m["total_chars"] == 26558893
    assert len(m["duplicates_dropped"]) == 1
    train_hashes = {e["sha256"] for e in m["files"]
                    if e["split"] == "train"}
    held_hashes = {e["sha256"] for e in m["files"]
                   if e["split"] in ("held", "probe")}
    assert not train_hashes & held_hashes  # no leakage by file/hash
    # RustV whole-repo probe: nothing trained
    assert m["summary"]["rustv"]["train_files"] == 0
    assert m["summary"]["rustv"]["probe_files"] == 57
    # stratified held-out exists for the big repos
    for repo in ("pluto", "rustos", "RustyIDE", "risky"):
        assert m["summary"][repo]["held_files"] >= 2


def test_pluto_share_capped():
    m = build_manifest()
    assert m["target_shares"]["pluto"] <= PLUTO_SHARE_CAP + 1e-9
    assert abs(sum(m["target_shares"].values()) - 1.0) < 0.01


def test_exact_1m_config():
    p = init_params(CFG, np.random.default_rng(0))
    assert sum(x.size for x in p.values()) == TARGET == 1024000
    assert CFG["vocab"] == 771 and CFG["tied"] == 1 and CFG["rope"] == 1


def test_tokenizer_roundtrip():
    merges = [tuple(x) for x in
              json.load(open("tokenizer/rust_bpe768.json"))["merges"]]
    bpe = FimBPE(merges)
    assert bpe.vocab == BPE_VOCAB + 3 == CFG["vocab"]
    text = "fn main() {\n    let mut xs: Vec<i64> = vec![1, 2];\n}\n"
    assert bpe.decode(bpe.encode(text)) == text
    assert max(bpe.encode(text)) < BPE_VOCAB


def test_fim_sequence_invariants():
    rng = np.random.default_rng(7)
    span = np.arange(1000, 1000 + FIM_SPAN, dtype=np.int64)
    seq = fim_sequence(span, rng)
    assert len(seq) == FIM_SPAN + 4
    assert seq[0] == PRE and seq[-1] == DOC_SEP
    suf_at = int(np.where(seq == SUF)[0][0])
    mid_at = int(np.where(seq == MID)[0][0])
    prefix, suffix, middle = seq[1:suf_at], seq[suf_at + 1:mid_at], \
        seq[mid_at + 1:-1]
    assert np.array_equal(np.concatenate([prefix, middle, suffix]), span)


def test_scan_optional_rustide_and_symlink_alias(tmp_path=None):
    # Joel's box layout: RustyIDE present, no rustide folder, and a
    # rustide -> RustyIDE symlink left from the first AIO check.
    # Neither may warn-as-missing nor double-scan RustyIDE.
    import tempfile
    with tempfile.TemporaryDirectory() as ws:
        os.makedirs(os.path.join(ws, "RustyIDE"))
        with open(os.path.join(ws, "RustyIDE", "a.rs"), "w") as f:
            f.write("fn a() {}\n")
        entries, dupes = scan(ws)
        assert [e["repo"] for e in entries] == ["RustyIDE"]
        os.symlink(os.path.join(ws, "RustyIDE"),
                   os.path.join(ws, "rustide"))
        entries, dupes = scan(ws)
        assert [e["repo"] for e in entries] == ["RustyIDE"]
        assert dupes == []
