"""tok-ai-mini v2: RoPE, SwiGLU/GELU/ReLU, tied embeddings, RMSNorm option.
Manual numpy backprop (gradient-checked in tests). Export TOKGPT02:
header + flags + BPE merges + token strings + float32 weights.
Flags: 1=rope 2=tied 4=swiglu 8=gelu 16=rmsnorm
"""
import numpy as np, struct, json

PRESETS = {
    "tiny": dict(d=64, layers=2, heads=4, ctx=128, mlp=192),
    "base": dict(d=96, layers=3, heads=4, ctx=192, mlp=256),
    "big":  dict(d=128, layers=4, heads=4, ctx=256, mlp=384),
    # Legacy scaled experiments (2026-12-19, superseded by ladder):
    "mini157k": dict(d=64,  layers=2, heads=4, ctx=128, mlp=192),
    "plus1m": dict(d=128, layers=5, heads=4, ctx=256, mlp=384),
    "mid5m":  dict(d=256, layers=7, heads=8, ctx=256, mlp=768),
    "big20m": dict(d=448, layers=8, heads=7, ctx=384, mlp=1792),
    # Erin exact ladder (2026-12-19), vocab=512, flags=0 shipped arch.
    # mlp width is the tuning knob that lands each count exactly:
    #   micro 128,000 | mini 256,000 | small 512,000
    #   medium 1,024,000 | large 10,240,000
    "micro":  dict(d=40,  layers=4, heads=2, ctx=416, mlp=132),
    "mini":   dict(d=56,  layers=5, heads=2, ctx=192, mlp=216),
    "small":  dict(d=84,  layers=6, heads=4, ctx=96,  mlp=240),
    "medium": dict(d=168, layers=4, heads=4, ctx=256, mlp=260),
    "large":  dict(d=352, layers=8, heads=8, ctx=192, mlp=1032),
}

def make_cfg(preset="base", vocab=512, rope=1, tied=1, act="swiglu", rms=1):
    c = dict(PRESETS[preset]); c.update(vocab=vocab, rope=rope, tied=tied, act=act, rms=rms)
    return c

def flags_of(cfg):
    return (cfg["rope"] | cfg["tied"] << 1 | (cfg["act"] == "swiglu") << 2
            | (cfg["act"] == "gelu") << 3 | cfg["rms"] << 4)

def init_params(cfg, rng):
    V, d, L, M = cfg["vocab"], cfg["d"], cfg["layers"], cfg["mlp"]
    s = lambda *sh, k=0.02: (rng.standard_normal(sh) * k).astype(np.float64)
    rs = 0.02 / np.sqrt(2 * L)  # scaled residual init (GPT-2 trick)
    p = {"tok_emb": s(V, d), "lnf_g": np.ones(d)}
    if not cfg["rms"]: p["lnf_b"] = np.zeros(d)
    if not cfg["rope"]: p["pos_emb"] = s(cfg["ctx"], d)
    if not cfg["tied"]:
        p["head"] = s(d, V); p["head_b"] = np.zeros(V)
    for i in range(L):
        q = f"l{i}."
        p[q+"ln1_g"] = np.ones(d); p[q+"ln2_g"] = np.ones(d)
        if not cfg["rms"]:
            p[q+"ln1_b"] = np.zeros(d); p[q+"ln2_b"] = np.zeros(d)
        p[q+"wqkv"] = s(d, 3*d); p[q+"bqkv"] = np.zeros(3*d)
        p[q+"wo"] = s(d, d, k=rs); p[q+"bo"] = np.zeros(d)
        if cfg["act"] == "swiglu":
            p[q+"wgate"] = s(d, M); p[q+"bgate"] = np.zeros(M)
            p[q+"wup"] = s(d, M); p[q+"bup"] = np.zeros(M)
        else:
            p[q+"w1"] = s(d, M); p[q+"b1"] = np.zeros(M)
        p[q+"w2"] = s(M, d, k=rs); p[q+"b2"] = np.zeros(d)
    return p

def order(cfg):
    o = ["tok_emb"]
    if not cfg["rope"]: o.append("pos_emb")
    for i in range(cfg["layers"]):
        q = f"l{i}."
        o += [q+"ln1_g"] + ([] if cfg["rms"] else [q+"ln1_b"])
        o += [q+"wqkv", q+"bqkv", q+"wo", q+"bo", q+"ln2_g"] + ([] if cfg["rms"] else [q+"ln2_b"])
        o += ([q+"wgate", q+"bgate", q+"wup", q+"bup"] if cfg["act"] == "swiglu"
              else [q+"w1", q+"b1"]) + [q+"w2", q+"b2"]
    o += ["lnf_g"] + ([] if cfg["rms"] else ["lnf_b"])
    if not cfg["tied"]: o += ["head", "head_b"]
    return o

def norm_fwd(x, g, b, rms):
    if rms:
        inv = 1.0 / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-5)
        xh = x * inv
        return xh * g, (xh, inv, g, True)
    mu = x.mean(-1, keepdims=True); xc = x - mu
    inv = 1.0 / np.sqrt((xc*xc).mean(-1, keepdims=True) + 1e-5)
    xh = xc * inv
    return xh * g + b, (xh, inv, g, False)

def norm_bwd(dy, cache):
    xh, inv, g, rms = cache; d = xh.shape[-1]
    dg = (dy * xh).sum(axis=tuple(range(dy.ndim - 1)))
    db = None if rms else dy.sum(axis=tuple(range(dy.ndim - 1)))
    dxh = dy * g
    if rms:
        dx = inv * (dxh - xh * (dxh * xh).mean(-1, keepdims=True))
    else:
        dx = inv / d * (d*dxh - dxh.sum(-1, keepdims=True) - xh*(dxh*xh).sum(-1, keepdims=True))
    return dx, dg, db

def rope_tables(T, hd):
    pos = np.arange(T)[:, None]
    freq = 1.0 / (10000.0 ** (np.arange(0, hd, 2) / hd))
    ang = pos * freq
    # float32: fp64 tables promoted rope_apply math to fp64
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

def rope_apply(x, cos, sin, inverse=False):
    # x (B,H,T,hd); rotate pairs (2i,2i+1)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    c, s = cos[None, None], sin[None, None] * (-1 if inverse else 1)
    out = np.empty_like(x)
    out[..., 0::2] = x1 * c - x2 * s
    out[..., 1::2] = x1 * s + x2 * c
    return out

def act_fwd(pre, kind):
    if kind == "relu": return np.maximum(pre, 0)
    # gelu tanh approx
    return 0.5 * pre * (1 + np.tanh(0.7978845608 * (pre + 0.044715 * pre**3)))

def act_bwd(dact, pre, kind):
    if kind == "relu": return dact * (pre > 0)
    u = 0.7978845608 * (pre + 0.044715 * pre**3)
    t = np.tanh(u)
    du = 0.7978845608 * (1 + 3 * 0.044715 * pre**2)
    return dact * (0.5 * (1 + t) + 0.5 * pre * (1 - t*t) * du)

def _check_loss_weights(loss_weights, shape):
    w = np.asarray(loss_weights, dtype=np.float64)
    if w.shape != shape:
        raise ValueError(f"loss_weights shape {w.shape} != {shape}")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("loss_weights must be finite, >=0, sum>0")
    return w


def forward(p, cfg, idx, targets=None, dropout=0.0, rng=None, label_smooth=0.0,
            loss_weights=None):
    # loss_weights (B,T): per-position CE weights (round S middle-only
    # FIM mask, ported from tok-ai-model model2); None = plain mean,
    # identical to before. Normalised by weight sum in fwd and bwd.
    if loss_weights is not None and label_smooth != 0.0:
        raise ValueError("loss_weights with label_smooth unsupported")
    B, T = idx.shape; d, H = cfg["d"], cfg["heads"]; hd = d // H
    x = p["tok_emb"][idx].copy()
    if not cfg["rope"]: x = x + p["pos_emb"][:T]
    cos = sin = None
    if cfg["rope"]: cos, sin = rope_tables(T, hd)
    mask = np.triu(np.ones((T, T), bool), 1)
    caches = []
    for i in range(cfg["layers"]):
        q = f"l{i}."
        h, c1 = norm_fwd(x, p[q+"ln1_g"], p.get(q+"ln1_b"), cfg["rms"])
        qkv = h @ p[q+"wqkv"] + p[q+"bqkv"]
        Q, K, Vv = [a.reshape(B, T, H, hd).transpose(0, 2, 1, 3) for a in np.split(qkv, 3, axis=-1)]
        if cfg["rope"]:
            Q = rope_apply(Q, cos, sin); K = rope_apply(K, cos, sin)
        att = (Q @ K.transpose(0, 1, 3, 2)) / np.sqrt(hd)
        att = np.where(mask, -1e30, att)
        att = att - att.max(-1, keepdims=True); e = np.exp(att); pr = e / e.sum(-1, keepdims=True)
        dmask = None
        prd = pr
        if dropout > 0:
            dmask = (rng.random(pr.shape) >= dropout) / (1 - dropout)
            prd = pr * dmask
        ao = (prd @ Vv).transpose(0, 2, 1, 3).reshape(B, T, d)
        x = x + ao @ p[q+"wo"] + p[q+"bo"]
        h2, c2 = norm_fwd(x, p[q+"ln2_g"], p.get(q+"ln2_b"), cfg["rms"])
        if cfg["act"] == "swiglu":
            gate = h2 @ p[q+"wgate"] + p[q+"bgate"]
            up = h2 @ p[q+"wup"] + p[q+"bup"]
            sig = 1 / (1 + np.exp(-gate)); silu = gate * sig
            act = silu * up
            caches.append((c1, h, Q, K, Vv, pr, prd, dmask, ao, c2, h2, gate, up, sig, act))
        else:
            pre = h2 @ p[q+"w1"] + p[q+"b1"]
            act = act_fwd(pre, cfg["act"])
            caches.append((c1, h, Q, K, Vv, pr, prd, dmask, ao, c2, h2, pre, None, None, act))
        x = x + act @ p[q+"w2"] + p[q+"b2"]
    xf, cf = norm_fwd(x, p["lnf_g"], p.get("lnf_b"), cfg["rms"])
    logits = xf @ (p["tok_emb"].T if cfg["tied"] else p["head"])
    if not cfg["tied"]: logits = logits + p["head_b"]
    if targets is None: return logits, (caches, cf, xf, cos, sin)
    z = logits - logits.max(-1, keepdims=True); e = np.exp(z); pr = e / e.sum(-1, keepdims=True)
    nll = -np.log(pr[np.arange(B)[:, None], np.arange(T)[None, :], targets] + 1e-12)
    if loss_weights is not None:
        w = _check_loss_weights(loss_weights, nll.shape)
        loss = (w * nll).sum() / w.sum()
    else:
        loss = nll.mean()
    if label_smooth > 0:
        loss = (1 - label_smooth) * loss - label_smooth * np.log(pr + 1e-12).mean()
    return loss, (caches, cf, xf, pr, cos, sin)

def backward(p, cfg, idx, targets, cache, label_smooth=0.0,
             loss_weights=None):
    caches, cf, xf, pr, cos, sin = cache
    B, T = idx.shape; d, H = cfg["d"], cfg["heads"]; hd = d // H
    g = {k: np.zeros_like(v) for k, v in p.items()}
    dl = pr.copy()
    dl[np.arange(B)[:, None], np.arange(T)[None, :], targets] -= (1 - label_smooth)
    if label_smooth > 0: dl -= label_smooth / cfg["vocab"]
    if loss_weights is not None:
        if label_smooth != 0.0:
            raise ValueError("loss_weights with label_smooth unsupported")
        w = _check_loss_weights(loss_weights, (B, T))
        dl *= (w / w.sum())[:, :, None]
    else:
        dl /= (B * T)
    if cfg["tied"]:
        g["tok_emb"] += dl.reshape(-1, cfg["vocab"]).T @ xf.reshape(-1, d)
        dxf = dl @ p["tok_emb"]
    else:
        g["head"] = xf.reshape(-1, d).T @ dl.reshape(-1, cfg["vocab"])
        g["head_b"] = dl.sum(axis=(0, 1)); dxf = dl @ p["head"].T
    dx, dg, db = norm_bwd(dxf, cf); g["lnf_g"] = dg
    if db is not None: g["lnf_b"] = db
    for i in reversed(range(cfg["layers"])):
        q = f"l{i}."
        c1, h, Q, K, Vv, prA, prd, dmask, ao, c2, h2, a1, a2, sig, act = caches[i]
        g[q+"w2"] = act.reshape(-1, cfg["mlp"]).T @ dx.reshape(-1, d); g[q+"b2"] = dx.sum(axis=(0, 1))
        dact = dx @ p[q+"w2"].T
        if cfg["act"] == "swiglu":
            gate, up = a1, a2
            dsilu = dact * up; dup = dact * (gate * sig)
            dgate = dsilu * sig * (1 + gate * (1 - sig))
            g[q+"wgate"] = h2.reshape(-1, d).T @ dgate.reshape(-1, cfg["mlp"]); g[q+"bgate"] = dgate.sum(axis=(0, 1))
            g[q+"wup"] = h2.reshape(-1, d).T @ dup.reshape(-1, cfg["mlp"]); g[q+"bup"] = dup.sum(axis=(0, 1))
            dh2 = dgate @ p[q+"wgate"].T + dup @ p[q+"wup"].T
        else:
            dpre = act_bwd(dact, a1, cfg["act"])
            g[q+"w1"] = h2.reshape(-1, d).T @ dpre.reshape(-1, cfg["mlp"]); g[q+"b1"] = dpre.sum(axis=(0, 1))
            dh2 = dpre @ p[q+"w1"].T
        dxn, dg, db = norm_bwd(dh2, c2); g[q+"ln2_g"] = dg
        if db is not None: g[q+"ln2_b"] = db
        dx = dx + dxn
        g[q+"wo"] = ao.reshape(-1, d).T @ dx.reshape(-1, d); g[q+"bo"] = dx.sum(axis=(0, 1))
        dao = (dx @ p[q+"wo"].T).reshape(B, T, H, hd).transpose(0, 2, 1, 3)
        dprd = dao @ Vv.transpose(0, 1, 3, 2); dV = prd.transpose(0, 1, 3, 2) @ dao
        dpr = dprd * dmask if dmask is not None else dprd
        datt = prA * (dpr - (dpr * prA).sum(-1, keepdims=True)) / np.sqrt(hd)
        dQ = datt @ K; dK = datt.transpose(0, 1, 3, 2) @ Q
        if cfg["rope"]:
            dQ = rope_apply(dQ, cos, sin, inverse=True)
            dK = rope_apply(dK, cos, sin, inverse=True)
        dqkv = np.concatenate([a.transpose(0, 2, 1, 3).reshape(B, T, d) for a in (dQ, dK, dV)], axis=-1)
        g[q+"wqkv"] = h.reshape(-1, d).T @ dqkv.reshape(-1, 3*d); g[q+"bqkv"] = dqkv.sum(axis=(0, 1))
        dh = dqkv @ p[q+"wqkv"].T
        dxn, dg, db = norm_bwd(dh, c1); g[q+"ln1_g"] = dg
        if db is not None: g[q+"ln1_b"] = db
        dx = dx + dxn
    np.add.at(g["tok_emb"], idx, dx)
    if not cfg["rope"]: g["pos_emb"][:T] += dx.sum(axis=0)
    return g

def export2(p, cfg, bpe, path):
    with open(path, "wb") as f:
        f.write(b"TOKGPT02")
        f.write(struct.pack("<7i", cfg["vocab"], cfg["d"], cfg["layers"], cfg["heads"],
                            cfg["ctx"], cfg["mlp"], flags_of(cfg)))
        f.write(struct.pack("<i", len(bpe.merges)))
        for a, b in bpe.merges: f.write(struct.pack("<2i", a, b))
        for tok in bpe.tokens:
            bs = tok.encode("latin-1")
            f.write(struct.pack("<B", len(bs))); f.write(bs)
        for k in order(cfg): f.write(p[k].astype("<f4").tobytes())

def load2(path):
    from bpe import BPE
    raw = open(path, "rb").read(); assert raw[:8] == b"TOKGPT02", raw[:8]
    vocab, d, L, H, ctx, mlp, flags = struct.unpack("<7i", raw[8:36])
    cfg = dict(vocab=vocab, d=d, layers=L, heads=H, ctx=ctx, mlp=mlp,
               rope=flags & 1, tied=(flags >> 1) & 1,
               act="swiglu" if flags & 4 else ("gelu" if flags & 8 else "relu"),
               rms=(flags >> 4) & 1)
    off = 36
    nm, = struct.unpack("<i", raw[off:off+4]); off += 4
    merges = []
    for _ in range(nm):
        a, b = struct.unpack("<2i", raw[off:off+8]); off += 8; merges.append((a, b))
    bpe = BPE(merges)
    for _ in range(vocab):
        ln = raw[off]; off += 1 + ln
    rng = np.random.default_rng(0)
    shapes = {k: v.shape for k, v in init_params(cfg, rng).items()}
    p = {}
    for k in order(cfg):
        n = int(np.prod(shapes[k]))
        p[k] = np.frombuffer(raw, "<f4", n, off).reshape(shapes[k]).astype(np.float64); off += 4 * n
    return p, cfg, bpe

def generate2(p, cfg, bpe, prompt, n=80, temp=0.8, topk=40, topp=0.95, rep_penalty=1.15, seed=1):
    rng = np.random.default_rng(seed)
    ids = bpe.encode(prompt)
    out = []
    for _ in range(n):
        ctx = np.array([ids[-cfg["ctx"]:]])
        logits = forward(p, cfg, ctx)[0][0, -1].copy()
        if rep_penalty != 1.0:  # CTRL-style: penalize already-seen tokens
            for t in set(ids[-64:]):
                logits[t] = logits[t] / rep_penalty if logits[t] > 0 else logits[t] * rep_penalty
        z = logits / max(temp, 1e-6)
        order_ = np.argsort(-z)
        if topk > 0: z[order_[topk:]] = -1e30
        z = z - z.max(); e = np.exp(z); pr = e / e.sum()
        if topp < 1.0:
            sp = np.sort(pr)[::-1]; cum = np.cumsum(sp)
            keep = set(np.argsort(-pr)[:max(1, int((cum < topp).sum()) + 1)].tolist())
            pr = np.array([pr[i] if i in keep else 0.0 for i in range(len(pr))]); pr /= pr.sum()
        nxt = int(rng.choice(len(pr), p=pr))
        ids.append(nxt); out.append(nxt)
    return prompt + bpe.decode(out)
