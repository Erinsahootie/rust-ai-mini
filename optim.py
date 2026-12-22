"""Muon + WSD helpers, copied from tok-ai-model/opt_cycle.py (cycle 1
winner recipe: Muon on hidden 2D matrices, AdamW elsewhere, WSD
warmup-stable-decay schedule). Kept dependency-free for the clone."""
import math, re

import numpy as np

HIDDEN = ("wqkv", "wo", "w1", "w2", "wgate", "wup")


def is_hidden(k):
    return bool(re.match(r"l\d+\.", k)) and k.split(".", 1)[1] in HIDDEN


def newton_schulz(g, steps=5):
    """Orthogonalize g (Muon). Coefficients from Keller Jordan's Muon.

    float32 (was float64): NS was ~39% of step time in fp64;
    fp32 max-abs diff vs fp64 measured 3.7e-05 on real grads,
    far below update noise. Muon reference runs bf16/fp32.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.astype(np.float32)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (np.linalg.norm(x) + 1e-7)
    for _ in range(steps):
        xx = x @ x.T
        x = a * x + (b * xx + c * (xx @ xx)) @ x
    return (x.T if transposed else x).astype(np.float32)


def wsd_lr(step, total, base, warm=10, decay_frac=0.2):
    if step <= warm:
        return base * step / warm
    decay_start = total * (1 - decay_frac)
    if step <= decay_start:
        return base
    frac = (step - decay_start) / max(1.0, total - decay_start)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
