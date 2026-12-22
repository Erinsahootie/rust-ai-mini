"""Post-hoc quantization eval for rust-ai-mini sandbox weights.

Same protocol as tok-ai-mini quantize_eval.py (Erin 2026-12-22):
round 2-D matrices to int8/int4/int2/1-bit per-tensor/per-channel,
1-D params stay float32, dequantize, held-out bpc delta vs float32
on encoded *_held.npy + rustv_probe (each capped, identical
windows per variant). No retraining; compute stays float32 after
dequant, so the win is size/load bandwidth, not speed.

Usage: python3 quantize_eval.py [--weights weights_rust_phase1.bin]
Writes quantize_receipt.json. Local only, nothing pushed.
Note: sandbox weights are the 600-step proof; AIO 3000/12000-step
weights live on Joel's box -- rerun there for shipping numbers.
"""
import argparse, glob, json, math, os, time

import numpy as np

from model2 import load2
from train_rust import CFG, eval_bpc
from bpe import BPE

CAP = 8192
VARIANTS = [("fp32", None, None), ("int8-tensor", 8, "tensor"),
            ("int8-channel", 8, "channel"), ("int4-tensor", 4, "tensor"),
            ("int4-channel", 4, "channel"), ("int2-channel", 2, "channel"),
            ("1bit-channel", 1, "channel")]


def quantize_matrix(w, bits, mode, axis):
    if mode == "tensor":
        scale = np.asarray(np.abs(w).max() if bits > 1
                           else np.abs(w).mean(), dtype=np.float64)
    else:
        red = tuple(i for i in range(w.ndim) if i != axis)
        scale = (np.abs(w).max(axis=red, keepdims=True) if bits > 1
                 else np.abs(w).mean(axis=red, keepdims=True))
    if bits == 1:
        return np.sign(w) * scale, int(np.prod(scale.shape))
    qmax = 2 ** (bits - 1) - 1
    s = np.where(scale == 0, 1.0, scale / qmax)
    return np.clip(np.round(w / s), -qmax, qmax) * s, \
        int(np.prod(scale.shape))


def quantize_params(p, bits, mode):
    out, n2d, n1d, nscales = {}, 0, 0, 0
    for k, w in p.items():
        if w.ndim == 2:
            axis = 0 if k == "tok_emb" else 1  # per token / per out-col
            out[k], ns = quantize_matrix(w.astype(np.float64), bits,
                                         mode, axis)
            n2d += w.size; nscales += ns
        else:
            out[k] = w.astype(np.float64); n1d += w.size
    return out, math.ceil(n2d * bits / 8) + 4 * n1d + 4 * nscales


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="weights_rust_phase1.bin")
    args = ap.parse_args()
    p, cfg, bpe = load2(args.weights)
    assert cfg == CFG, (cfg, CFG)
    splits = {}
    for path in sorted(glob.glob("encoded/*_held.npy")) + \
            ["encoded/rustv_probe.npy"]:
        splits[os.path.basename(path)[:-4]] = np.load(path)[:CAP]
    overhead = os.path.getsize(args.weights) - 4 * sum(
        w.size for w in p.values())
    rows, base = [], None
    for name, bits, mode in VARIANTS:
        if bits is None:
            pq = {k: w.astype(np.float64) for k, w in p.items()}
            payload = 4 * sum(w.size for w in p.values())
        else:
            pq, payload = quantize_params(p, bits, mode)
        p32 = {k: w.astype(np.float32) for k, w in pq.items()}
        evs = {s: eval_bpc(p32, bpe, toks, cap=CAP)
               for s, toks in splits.items()}
        held = [v for s, v in evs.items() if s.endswith("_held")]
        mean_bpc = round(sum(v["bits_per_char"] * v["eval_chars"]
                             for v in held)
                         / sum(v["eval_chars"] for v in held), 4)
        if base is None:
            base = mean_bpc
        rows.append(dict(variant=name, payload_bytes=payload,
                         file_bytes_est=payload + overhead,
                         held_bpc=mean_bpc,
                         rustv_probe_bpc=evs["rustv_probe"]["bits_per_char"],
                         delta_held_bpc=round(mean_bpc - base, 4)))
        print(rows[-1], flush=True)
    receipt = dict(weights=args.weights, cap_tokens_per_split=CAP,
                   header_overhead_bytes=overhead, rows=rows,
                   note="sandbox 600-step weights; rerun on AIO "
                        "weights for shipping numbers")
    json.dump(receipt, open("quantize_receipt.json", "w"), indent=1)
    print("wrote quantize_receipt.json")


if __name__ == "__main__":
    main()
