"""Round X: pack_inspect structural walk, both magics, corruption
classes load_int8/load2 miss or report without offsets."""
import binascii, os, struct, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from bpe import BPE
from int8_pack import pack_params
from model2 import export2, init_params
from pack_inspect import cfg_shapes, inspect_pack, main

SMALL = dict(vocab=97, d=32, layers=2, heads=4, ctx=64, mlp=64,
             rope=1, tied=1, act="relu", rms=0)


def _packs(td):
    p = init_params(SMALL, np.random.default_rng(0))
    q2 = os.path.join(td, "m.int8.bin")
    pack_params(p, SMALL, BPE([]), q2)
    fp = os.path.join(td, "m.bin")
    export2(p, SMALL, BPE([]), fp)
    return q2, fp


def _fix_crc(raw):
    raw = bytearray(raw)
    raw[-4:] = struct.pack(
        "<I", binascii.crc32(bytes(raw[:-4])) & 0xFFFFFFFF)
    return bytes(raw)


def test_both_magics_ok_and_identity():
    with tempfile.TemporaryDirectory() as td:
        q2, fp = _packs(td)
        for path, magic in ((q2, "TOKGPTQ2"), (fp, "TOKGPT02")):
            rep = inspect_pack(path, expect_params=sum(
                int(np.prod(s)) for s in cfg_shapes(SMALL)[1].values()))
            assert rep["ok"], rep["errors"]
            assert rep["magic"] == magic
            assert rep["cfg"]["vocab"] == 97
            assert len(rep["sha256"]) == 64
            assert rep["merges"]["count"] == 0
            assert rep["tokens"]["count"] == 97
            names = [t["name"] for t in rep["tensors"]]
            assert names == cfg_shapes(SMALL)[0]
        rep = inspect_pack(q2)
        assert rep["crc"]["ok"]
        assert all(t["kind"] == "int8-channel"
                   for t in rep["tensors"] if len(t["shape"]) == 2)
        assert inspect_pack(fp)["crc"] is None
        assert main([q2]) == 0


def test_crc_flip_and_truncation_and_trailing():
    with tempfile.TemporaryDirectory() as td:
        q2, fp = _packs(td)
        raw = bytearray(open(q2, "rb").read())
        raw[-10] ^= 0xFF
        open(q2, "wb").write(bytes(raw))
        rep = inspect_pack(q2)
        assert not rep["ok"] and not rep["crc"]["ok"]
        assert any("CRC32" in e["error"] for e in rep["errors"])
        assert main([q2]) == 2
        # truncated mid-tensor: offset named, walk stops cleanly
        q2b, _ = _packs(td)
        raw = open(q2b, "rb").read()
        open(q2b, "wb").write(raw[:-40])
        rep = inspect_pack(q2b)
        assert not rep["ok"]
        assert any("truncated" in e["error"] for e in rep["errors"])
        # trailing bytes on fp32: load2 ignores, inspector refuses
        with open(fp, "ab") as f:
            f.write(b"junk")
        rep = inspect_pack(fp)
        assert not rep["ok"]
        assert any("trailing" in e["error"] for e in rep["errors"])


def test_semantic_corruption_with_valid_crc():
    """Patch + repair CRC: only the structural checks can catch it."""
    with tempfile.TemporaryDirectory() as td:
        q2, _ = _packs(td)
        rep = inspect_pack(q2)
        emb = rep["tensors"][0]
        assert emb["name"] == "tok_emb"
        scales_off = emb["offset"] + 4  # kind+axis+n_scales
        payload_off = scales_off + 4 * emb["n_scales"]
        raw = bytearray(open(q2, "rb").read())
        # -128 payload value
        raw[payload_off] = 0x80
        open(q2, "wb").write(_fix_crc(raw))
        rep = inspect_pack(q2)
        assert rep["crc"]["ok"] and not rep["ok"]
        assert any("-128" in e["error"] for e in rep["errors"])
        # negative scale
        q2, _ = _packs(td)
        raw = bytearray(open(q2, "rb").read())
        raw[scales_off:scales_off + 4] = struct.pack("<f", -1.0)
        open(q2, "wb").write(_fix_crc(raw))
        rep = inspect_pack(q2)
        assert not rep["ok"]
        assert any("scales" in e["error"] for e in rep["errors"])
        # NaN in a 1-D fp32 tensor
        q2, _ = _packs(td)
        rep = inspect_pack(q2)
        one_d = next(t for t in rep["tensors"]
                     if t["kind"] == "fp32")
        raw = bytearray(open(q2, "rb").read())
        off = one_d["offset"] + 1
        raw[off:off + 4] = struct.pack("<f", float("nan"))
        open(q2, "wb").write(_fix_crc(raw))
        rep = inspect_pack(q2)
        assert not rep["ok"]
        assert any("non-finite" in e["error"]
                   for e in rep["errors"])


def test_bad_magic_merge_and_expect_mismatch():
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "x.bin")
        open(path, "wb").write(b"NOPE" + b"\x00" * 64)
        rep = inspect_pack(path)
        assert not rep["ok"] and "bad magic" in rep["errors"][0]["error"]
        open(path, "wb").write(b"TOKGPTQ2" + b"\x00" * 10)
        assert not inspect_pack(path)["ok"]  # short header
        q2, _ = _packs(td)
        rep = inspect_pack(q2, expect_cfg=dict(vocab=771))
        assert not rep["ok"]
        assert any("expected 771" in e["error"]
                   for e in rep["errors"])
        assert main([os.path.join(td, "missing.bin")]) == 3
        # merge referencing a not-yet-created token
        p = init_params(dict(SMALL, vocab=99),
                        np.random.default_rng(0))
        bad = os.path.join(td, "badmerge.int8.bin")
        pack_params(p, dict(SMALL, vocab=99),
                    BPE([(0, 1), (2, 3)]), bad)
        raw = bytearray(open(bad, "rb").read())
        raw[44:48] = struct.pack("<i", 500)  # merge0.b, hdr36+cnt4+a4
        open(bad, "wb").write(_fix_crc(raw))
        rep = inspect_pack(bad)
        assert not rep["ok"]
        assert any("not yet created" in e["error"]
                   for e in rep["errors"])


def test_real_sandbox_packs_if_present():
    for path in ("weights_rust_phase1.int8.bin",
                 "weights_rust_phase1.bin",
                 "weights_medium_cycle6.int8.bin",
                 "weights_medium_cycle6.bin"):
        if os.path.isfile(path):
            rep = inspect_pack(
                path, expect_params=1024000,
                expect_cfg=dict(vocab=771, d=224, layers=2,
                                heads=7, ctx=256, mlp=496))
            assert rep["ok"], (path, rep["errors"])
            assert rep["merges"]["count"] == 671


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
