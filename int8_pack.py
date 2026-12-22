"""Int8 per-channel shipping pack: TOKGPT02 (fp32) -> TOKGPTQ2.

Local-only prep (2026-12-22), same file in tok-ai-mini and
rust-ai-mini (identical model2 export shape, 1,024,000 params).
Measured basis: int8 per-channel is free -- tok cycle6 delta
-0.0001 bpc, rust phase1 +0.0001 bpc, 4.10MB -> ~1.07MB
(quantize_receipt.json in both repos). Int4 costs +0.02..0.04 bpc,
int2/1-bit destroy post-hoc; ship int8.

Format TOKGPTQ2 (all little-endian, deterministic, no JSON):
  magic        8 bytes  b"TOKGPTQ2"  (Q1 was the old per-tensor
                        char-model pack in quantize.py; do not reuse)
  cfg          7 x i32  vocab d layers heads ctx mlp flags
                        (identical to TOKGPT02, flags: 1 rope 2 tied
                        4 swiglu 8 gelu 16 rmsnorm)
  merges       i32 n, then n x (i32, i32)
  tokens       i32 n_tokens, then n_tokens x (u8 len, bytes).
               Explicit count: TOKGPT02 files carry vocab strings
               (incl. FIM specials) but load2 rebuilds a BPE with
               only vocab-3 tokens -- trusting vocab here misaligns
               the payload, so Q2 states the count.
  tensors      in model2.order(cfg); shapes derived from cfg, so a
               loader needs no names/sizes table. Per tensor:
                 u8 kind   0 = float32 payload, 1 = int8-channel
                 if kind 1: u8 axis (0 = per-row, 1 = per-column),
                            u16 n_scales, n_scales x f32 scales,
                            int8 payload (row-major, values -127..127)
                 if kind 0: f32 payload (row-major)
  trailer      u32 CRC32 of every preceding byte

Quantization: symmetric per-channel, scale = max|w|/127 per channel
(tok_emb per-row/token, other matrices per output column), 1-D
params (biases, norm gains) stay float32. Zero channel -> scale 1.
Dequantize on load: w = q * scale[channel]; compute stays float32,
so this buys file size / load bandwidth / IDE embedding, not speed
(no int kernels in the Tok runtime yet -- measured in receipt).

Tok IDE loader pseudocode: read magic+cfg, merges, tokens; derive
shapes from cfg exactly like model2.init_params; per tensor read
kind/axis/scales/payload, dequantize into the fp32 weight arrays;
verify CRC32 before first use; refuse truncated/trailing bytes.

Usage:
  python3 int8_pack.py pack weights_medium_cycle6.bin
  python3 int8_pack.py verify weights_medium_cycle6.int8.bin
  python3 int8_pack.py bench  weights_medium_cycle6.bin
Writes int8_pack_receipt.json (bench). Weights/packs gitignored.
"""
import argparse, binascii, json, os, struct, sys, time

import numpy as np

from model2 import export2, flags_of, forward, init_params, load2, order

MAGIC = b"TOKGPTQ2"
QMAX = 127


def channel_axis(name):
    return 0 if name == "tok_emb" else 1


def quantize_channel(w, axis):
    """fp array -> (int8 q, f32 scales, dequantized fp64)."""
    red = tuple(i for i in range(w.ndim) if i != axis)
    scale = np.abs(w).max(axis=red) / QMAX
    scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
    shape = [1] * w.ndim
    shape[axis] = -1
    q = np.clip(np.round(w / scale.reshape(shape)), -QMAX, QMAX)
    q = q.astype(np.int8)
    return q, scale, q.astype(np.float64) * scale.reshape(shape)


def pack_params(p, cfg, bpe, path):
    """Write TOKGPTQ2. Returns per-tensor max abs dequant error."""
    buf = bytearray()
    buf += MAGIC
    buf += struct.pack("<7i", cfg["vocab"], cfg["d"], cfg["layers"],
                       cfg["heads"], cfg["ctx"], cfg["mlp"],
                       flags_of(cfg))
    buf += struct.pack("<i", len(bpe.merges))
    for a, b in bpe.merges:
        buf += struct.pack("<2i", a, b)
    tokens = list(bpe.tokens)
    if cfg["vocab"] - len(tokens) == 3:
        # load2 drops the FIM special strings; restore the known
        # convention (ids vocab-3..vocab-1) so the pack is complete
        tokens += ["<fim_pre>", "<fim_suf>", "<fim_mid>"]
    buf += struct.pack("<i", len(tokens))
    for tok in tokens:
        bs = tok.encode("latin-1")
        assert len(bs) < 256
        buf += struct.pack("<B", len(bs)) + bs
    errors = {}
    for k in order(cfg):
        w = p[k].astype(np.float64)
        if w.ndim == 2:
            axis = channel_axis(k)
            q, scales, dq = quantize_channel(w, axis)
            errors[k] = float(np.abs(dq - w).max())
            buf += struct.pack("<BBH", 1, axis, len(scales))
            buf += scales.astype("<f4").tobytes()
            buf += q.tobytes()
        else:
            errors[k] = 0.0
            buf += struct.pack("<B", 0)
            buf += w.astype("<f4").tobytes()
    buf += struct.pack("<I", binascii.crc32(bytes(buf)) & 0xFFFFFFFF)
    open(path, "wb").write(bytes(buf))
    return errors


def load_int8(path):
    """TOKGPTQ2 -> (params fp32, cfg, bpe). Refuses corrupt files."""
    from bpe import BPE
    raw = open(path, "rb").read()
    if len(raw) < 8 + 28 + 4 or raw[:8] != MAGIC:
        raise ValueError(f"not a TOKGPTQ2 pack: {path}")
    crc_stored, = struct.unpack("<I", raw[-4:])
    if binascii.crc32(raw[:-4]) & 0xFFFFFFFF != crc_stored:
        raise ValueError("CRC32 mismatch (corrupt/truncated pack)")
    vocab, d, L, H, ctx, mlp, flags = struct.unpack("<7i", raw[8:36])
    cfg = dict(vocab=vocab, d=d, layers=L, heads=H, ctx=ctx, mlp=mlp,
               rope=flags & 1, tied=(flags >> 1) & 1,
               act="swiglu" if flags & 4 else
               ("gelu" if flags & 8 else "relu"),
               rms=(flags >> 4) & 1)
    off = 36
    nm, = struct.unpack("<i", raw[off:off + 4]); off += 4
    merges = []
    for _ in range(nm):
        a, b = struct.unpack("<2i", raw[off:off + 8]); off += 8
        merges.append((a, b))
    bpe = BPE(merges)
    n_tokens, = struct.unpack("<i", raw[off:off + 4]); off += 4
    for _ in range(n_tokens):
        off += 1 + raw[off]
    shapes = {k: v.shape for k, v in
              init_params(cfg, np.random.default_rng(0)).items()}
    p = {}
    for k in order(cfg):
        kind = raw[off]; off += 1
        n = int(np.prod(shapes[k]))
        if kind == 0:
            p[k] = np.frombuffer(raw, "<f4", n, off) \
                .reshape(shapes[k]).astype(np.float32)
            off += 4 * n
        elif kind == 1:
            axis, n_scales = struct.unpack("<BH", raw[off:off + 3])
            off += 3
            if axis not in (0, 1) or n_scales != shapes[k][axis]:
                raise ValueError(f"bad channel header for {k}")
            scales = np.frombuffer(raw, "<f4", n_scales, off)
            off += 4 * n_scales
            q = np.frombuffer(raw, np.int8, n, off).reshape(shapes[k])
            off += n
            shape = [1] * q.ndim
            shape[axis] = -1
            p[k] = (q.astype(np.float32)
                    * scales.reshape(shape)).astype(np.float32)
        else:
            raise ValueError(f"unknown tensor kind {kind} for {k}")
    if off != len(raw) - 4:
        raise ValueError(f"trailing/truncated payload: off {off} "
                         f"vs {len(raw) - 4}")
    return p, cfg, bpe


def _median_time(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def bench(weights, pack_path, receipt="int8_pack_receipt.json"):
    p, cfg, bpe = load2(weights)
    errors = pack_params(p, cfg, bpe, pack_path)
    pq, cfgq, _ = load_int8(pack_path)
    assert cfgq == cfg
    params = sum(x.size for x in p.values())
    # logits parity on a fixed seq-128 window
    rng = np.random.default_rng(0)
    ids = rng.integers(0, cfg["vocab"], (1, 128))
    p32 = {k: v.astype(np.float32) for k, v in p.items()}
    la = forward(p32, cfg, ids)[0][0, -1]
    lb = forward(pq, cfg, ids)[0][0, -1]
    load_fp = _median_time(lambda: load2(weights), 11)
    load_q = _median_time(lambda: load_int8(pack_path), 11)
    fwd_fp = _median_time(lambda: forward(p32, cfg, ids), 11)
    fwd_q = _median_time(lambda: forward(pq, cfg, ids), 11)
    out = dict(
        weights=weights, pack=pack_path, params=params, cfg=cfg,
        fp32_bytes=os.path.getsize(weights),
        int8_bytes=os.path.getsize(pack_path),
        ratio=round(os.path.getsize(weights)
                    / os.path.getsize(pack_path), 3),
        max_abs_err_overall=max(errors.values()),
        max_abs_err_by_tensor={k: round(v, 6) for k, v in errors.items()
                               if v > 0},
        logits_maxdiff_seq128=float(np.abs(la - lb).max()),
        logits_argmax_same=bool(la.argmax() == lb.argmax()),
        load_median_s=dict(fp32=round(load_fp, 4), int8=round(load_q, 4)),
        forward_median_s_seq128_batch1=dict(
            fp32=round(fwd_fp, 4), int8_dequant=round(fwd_q, 4)),
        note="compute stays float32 after dequant-on-load; win is "
             "size/load/embedding, not forward speed; quality delta "
             "in quantize_receipt.json (int8-channel ~free)")
    json.dump(out, open(receipt, "w"), indent=1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["pack", "verify", "bench"])
    ap.add_argument("weights")
    ap.add_argument("--out", help="pack path (default <stem>.int8.bin)")
    args = ap.parse_args()
    stem = args.weights[:-4] if args.weights.endswith(".bin") \
        else args.weights
    pack_path = args.out or stem + ".int8.bin"
    if args.cmd == "pack":
        p, cfg, bpe = load2(args.weights)
        errors = pack_params(p, cfg, bpe, pack_path)
        print(pack_path, os.path.getsize(pack_path), "bytes, max err",
              max(errors.values()))
    elif args.cmd == "verify":
        p, cfg, _ = load_int8(args.weights)
        print("OK", args.weights, sum(x.size for x in p.values()),
              "params cfg", cfg)
    else:
        print(json.dumps(bench(args.weights, pack_path), indent=1))


if __name__ == "__main__":
    main()
