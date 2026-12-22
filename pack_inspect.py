"""Pack CRC/header/structure inspector -- round X (local, 2026-12-22).

Stdlib only, no numpy, loads no weights into arrays: walks a
TOKGPTQ2 (int8, int8_pack.py) or TOKGPT02 (fp32, model2.export2)
file byte-exactly and reports everything a loader would trip on,
with offsets, instead of load_int8's first-exception or
ide_host's header+CRC-bool. Use before step-0 eval, before
embedding a pack in the IDE, or when a pack arrives from the AIO
and you want identity (sha256/cfg/merges) + integrity in one go.

Checks (errors = refuse; warnings = loadable but suspicious):
  magic, cfg sanity (positive, d%heads==0, known flag bits only)
  merges: count, each id < 97+index (BPE construction order --
          merge i creates token 97+i, so it may only reference
          earlier tokens), duplicate merge pairs
  tokens: Q2 explicit count vs vocab (== vocab, or vocab-3 for a
          pack written before FIM-string restore -- warning);
          02 carries exactly vocab strings (no count field).
          Empty token strings, FIM specials at the tail (Q2).
  tensors in model2.order(cfg), shapes derived from cfg:
          Q2 kind byte, axis, n_scales == shape[axis], scales
          finite and > 0, int8 payload has no -128 (quantizer
          range is -127..127; -128 means corruption or a foreign
          quantizer), 1-D/fp32 payloads finite
          02 fp32 payloads finite; trailing bytes are an ERROR
          here (model2.load2 silently ignores them)
  Q2 CRC32 trailer stored vs computed; exact end-of-payload
  sha256 + size + param count for receipt identity

Corrupt input never raises: inspect_pack returns a report dict
with ok=False and errors=[{offset, error}, ...] (walk stops at
the first structural break; CRC/sha still reported). CLI exit
0 ok / 2 corrupt-or-mismatch / 3 usage-io. Nothing written.

Usage:
  python3 pack_inspect.py weights_rust_phase1.int8.bin
  python3 pack_inspect.py --json --expect-params 1024000 pack.bin
  python3 pack_inspect.py --expect-cfg vocab=771,d=224,layers=2,heads=7,ctx=256,mlp=496 pack.bin
"""
import argparse, array, binascii, hashlib, json, math, struct, sys

MAGICS = {b"TOKGPTQ2": "TOKGPTQ2", b"TOKGPT02": "TOKGPT02"}
BASE_TOKENS = 97  # bpe.BASE: printable ASCII + \n + \x00
FIM_SPECIALS = ["<fim_pre>", "<fim_suf>", "<fim_mid>"]
KNOWN_FLAGS = 0b11111


def cfg_shapes(cfg):
    """model2.init_params shapes + order(cfg), derived, no numpy."""
    V, d, L, M = cfg["vocab"], cfg["d"], cfg["layers"], cfg["mlp"]
    shapes = {"tok_emb": (V, d), "lnf_g": (d,)}
    if not cfg["rms"]:
        shapes["lnf_b"] = (d,)
    if not cfg["rope"]:
        shapes["pos_emb"] = (cfg["ctx"], d)
    if not cfg["tied"]:
        shapes["head"] = (d, V)
        shapes["head_b"] = (V,)
    for i in range(L):
        q = f"l{i}."
        shapes[q + "ln1_g"] = (d,)
        shapes[q + "ln2_g"] = (d,)
        if not cfg["rms"]:
            shapes[q + "ln1_b"] = (d,)
            shapes[q + "ln2_b"] = (d,)
        shapes[q + "wqkv"] = (d, 3 * d)
        shapes[q + "bqkv"] = (3 * d,)
        shapes[q + "wo"] = (d, d)
        shapes[q + "bo"] = (d,)
        if cfg["act"] == "swiglu":
            shapes[q + "wgate"] = (d, M)
            shapes[q + "bgate"] = (M,)
            shapes[q + "wup"] = (d, M)
            shapes[q + "bup"] = (M,)
        else:
            shapes[q + "w1"] = (d, M)
            shapes[q + "b1"] = (M,)
        shapes[q + "w2"] = (M, d)
        shapes[q + "b2"] = (d,)
    order = ["tok_emb"]
    if not cfg["rope"]:
        order.append("pos_emb")
    for i in range(L):
        q = f"l{i}."
        order += [q + "ln1_g"] + ([] if cfg["rms"] else [q + "ln1_b"])
        order += [q + "wqkv", q + "bqkv", q + "wo", q + "bo",
                  q + "ln2_g"] + ([] if cfg["rms"] else [q + "ln2_b"])
        order += ([q + "wgate", q + "bgate", q + "wup", q + "bup"]
                  if cfg["act"] == "swiglu"
                  else [q + "w1", q + "b1"]) + [q + "w2", q + "b2"]
    order += ["lnf_g"] + ([] if cfg["rms"] else ["lnf_b"])
    if not cfg["tied"]:
        order += ["head", "head_b"]
    return order, shapes


class _Walk:
    """Bounds-checked cursor; first structural break stops the walk."""

    def __init__(self, raw, limit):
        self.raw, self.limit, self.off = raw, limit, 0
        self.errors, self.warnings = [], []
        self.broken = False  # structural break: stop walking

    def err(self, msg, offset=None):
        self.errors.append(dict(
            offset=self.off if offset is None else offset, error=msg))

    def need(self, n, what):
        if self.off + n > self.limit:
            self.err(f"truncated: {what} needs {n} bytes at "
                     f"{self.off}, payload ends {self.limit}")
            self.broken = True
            return False
        return True

    def take(self, fmt, what):
        n = struct.calcsize(fmt)
        if not self.need(n, what):
            return None
        vals = struct.unpack_from(fmt, self.raw, self.off)
        self.off += n
        return vals


def _finite_f32(raw, off, n):
    """Count non-finite f32 in raw[off:off+4n]; first bad index."""
    bad, first = 0, None
    vals = array.array("f")
    vals.frombytes(raw[off:off + 4 * n])
    if sys.byteorder == "big":
        vals.byteswap()
    for i, v in enumerate(vals):
        if not math.isfinite(v):
            bad += 1
            if first is None:
                first = i
    return bad, first


def inspect_pack(path, expect_cfg=None, expect_params=None):
    """Report dict; ok=False on any error. Never raises on bad data
    (OSError for a missing file still propagates to the caller)."""
    raw = open(path, "rb").read()
    rep = dict(path=str(path), size=len(raw),
               sha256=hashlib.sha256(raw).hexdigest(),
               magic=None, cfg=None, params=None, merges=None,
               tokens=None, tensors=[], crc=None,
               errors=[], warnings=[], ok=False)
    if len(raw) < 36:
        rep["errors"].append(dict(
            offset=0, error=f"file is {len(raw)} bytes, header "
                            "alone is 36"))
        return rep
    rep["magic"] = MAGICS.get(raw[:8])
    if rep["magic"] is None:
        rep["errors"].append(dict(
            offset=0, error=f"bad magic {raw[:8]!r}, want "
                            "TOKGPTQ2 or TOKGPT02"))
        return rep
    q2 = rep["magic"] == "TOKGPTQ2"
    vocab, d, layers, heads, ctx, mlp, flags = struct.unpack(
        "<7i", raw[8:36])
    cfg = dict(vocab=vocab, d=d, layers=layers, heads=heads, ctx=ctx,
               mlp=mlp, rope=flags & 1, tied=(flags >> 1) & 1,
               act="swiglu" if flags & 4 else
               ("gelu" if flags & 8 else "relu"),
               rms=(flags >> 4) & 1, flags=flags)
    rep["cfg"] = cfg
    w = _Walk(raw, len(raw) - 4 if q2 else len(raw))
    w.off = 36
    if not (vocab > 0 and d > 0 and layers > 0 and heads > 0
            and ctx > 0 and mlp > 0):
        w.err(f"implausible cfg {cfg}", offset=8)
    elif d % heads:
        w.err(f"d={d} not divisible by heads={heads}", offset=8)
    if flags & ~KNOWN_FLAGS:
        w.err(f"unknown flag bits {flags & ~KNOWN_FLAGS:#x} "
              f"(flags={flags})", offset=32)
    if flags & 4 and flags & 8:
        w.err("both swiglu and gelu flag bits set", offset=32)
    if expect_cfg:
        for k, v in expect_cfg.items():
            if cfg.get(k) != v:
                w.err(f"cfg {k}={cfg.get(k)}, expected {v}", offset=8)
    if q2:
        stored, = struct.unpack("<I", raw[-4:])
        computed = binascii.crc32(raw[:-4]) & 0xFFFFFFFF
        rep["crc"] = dict(stored=stored, computed=computed,
                          ok=stored == computed)
        if stored != computed:
            w.err(f"CRC32 mismatch stored {stored:#010x} "
                  f"computed {computed:#010x}",
                  offset=len(raw) - 4)
    if w.errors and (vocab <= 0 or d <= 0 or layers <= 0
                     or heads <= 0 or ctx <= 0 or mlp <= 0):
        rep["errors"], rep["warnings"] = w.errors, w.warnings
        return rep

    # merges
    got = w.take("<i", "merge count")
    if got is None:
        rep["errors"], rep["warnings"] = w.errors, w.warnings
        return rep
    n_merges, = got
    merges, seen = [], set()
    if n_merges < 0:
        w.err(f"negative merge count {n_merges}", offset=36)
        n_merges = 0
    for i in range(n_merges):
        got = w.take("<2i", f"merge {i}")
        if got is None:
            break
        a, b = got
        merges.append([a, b])
        if not (0 <= a < BASE_TOKENS + i
                and 0 <= b < BASE_TOKENS + i):
            w.err(f"merge {i} ({a},{b}) references token >= "
                  f"{BASE_TOKENS + i} (not yet created)",
                  offset=w.off - 8)
        if (a, b) in seen:
            w.warnings.append(dict(offset=w.off - 8,
                                   warning=f"duplicate merge {i} "
                                           f"({a},{b})"))
        seen.add((a, b))
    rep["merges"] = dict(count=n_merges, pairs=merges)
    if BASE_TOKENS + n_merges > vocab:
        w.warnings.append(dict(
            offset=36, warning=f"97+merges={BASE_TOKENS + n_merges}"
                               f" > vocab={vocab}"))
    if w.broken:
        rep["errors"], rep["warnings"] = w.errors, w.warnings
        return rep

    # token strings
    if q2:
        got = w.take("<i", "token count")
        if got is None:
            rep["errors"], rep["warnings"] = w.errors, w.warnings
            return rep
        n_tokens, = got
        if n_tokens == vocab - 3:
            w.warnings.append(dict(
                offset=w.off - 4,
                warning="n_tokens == vocab-3: FIM special strings "
                        "absent (pre-restore pack)"))
        elif n_tokens != vocab:
            w.err(f"n_tokens={n_tokens} != vocab={vocab} "
                  "(and not vocab-3)", offset=w.off - 4)
    else:
        n_tokens = vocab  # TOKGPT02: exactly vocab, no count field
    tokens = []
    for i in range(max(n_tokens, 0)):
        if not w.need(1, f"token {i} length"):
            break
        ln = raw[w.off]
        w.off += 1
        if not w.need(ln, f"token {i} bytes"):
            break
        tokens.append(raw[w.off:w.off + ln].decode("latin-1"))
        w.off += ln
        if ln == 0:
            w.err(f"token {i} is empty string", offset=w.off - 1)
    rep["tokens"] = dict(count=n_tokens, strings=tokens)
    if q2 and n_tokens == vocab \
            and vocab - BASE_TOKENS - n_merges == 3 \
            and tokens[-3:] != FIM_SPECIALS:
        w.warnings.append(dict(
            offset=None, warning=f"last 3 tokens {tokens[-3:]!r} "
                                 "are not the FIM specials"))
    if w.broken:
        rep["errors"], rep["warnings"] = w.errors, w.warnings
        return rep

    # tensors
    order, shapes = cfg_shapes(cfg)
    rep["params"] = sum(math.prod(shapes[k]) for k in order)
    if expect_params is not None and rep["params"] != expect_params:
        w.err(f"params={rep['params']}, expected {expect_params}",
              offset=8)
    for k in order:
        shape = shapes[k]
        n = math.prod(shape)
        row = dict(name=k, shape=list(shape), offset=w.off)
        if not q2:
            row["kind"] = "fp32"
            if not w.need(4 * n, f"tensor {k}"):
                rep["tensors"].append(row)
                break
            bad, first = _finite_f32(raw, w.off, n)
            if bad:
                w.err(f"tensor {k}: {bad} non-finite fp32 "
                      f"(first at element {first})", offset=w.off)
            w.off += 4 * n
            rep["tensors"].append(row)
            continue
        got = w.take("<B", f"tensor {k} kind")
        if got is None:
            rep["tensors"].append(row)
            break
        kind, = got
        if kind == 0:
            row["kind"] = "fp32"
            if len(shape) == 2:
                w.warnings.append(dict(
                    offset=row["offset"],
                    warning=f"2-D tensor {k} stored fp32 "
                            "(pack_params quantizes 2-D)"))
            if not w.need(4 * n, f"tensor {k}"):
                rep["tensors"].append(row)
                break
            bad, first = _finite_f32(raw, w.off, n)
            if bad:
                w.err(f"tensor {k}: {bad} non-finite fp32 "
                      f"(first at element {first})", offset=w.off)
            w.off += 4 * n
        elif kind == 1:
            row["kind"] = "int8-channel"
            got = w.take("<BH", f"tensor {k} channel header")
            if got is None:
                rep["tensors"].append(row)
                break
            axis, n_scales = got
            row.update(axis=axis, n_scales=n_scales)
            if len(shape) != 2:
                w.err(f"tensor {k} shape {shape} stored "
                      "int8-channel (1-D stays fp32)",
                      offset=row["offset"])
            elif axis not in (0, 1) or n_scales != shape[axis]:
                w.err(f"tensor {k}: axis={axis} n_scales={n_scales},"
                      f" shape {shape} wants n_scales="
                      f"{shape[axis] if axis in (0, 1) else '?'}",
                      offset=row["offset"] + 1)
            if not w.need(4 * n_scales, f"tensor {k} scales"):
                rep["tensors"].append(row)
                break
            scales = struct.unpack_from(f"<{n_scales}f", raw, w.off)
            bad_scales = [i for i, s in enumerate(scales)
                          if not math.isfinite(s) or s <= 0]
            if bad_scales:
                w.err(f"tensor {k}: {len(bad_scales)} scales "
                      f"non-finite/<=0 (first channel "
                      f"{bad_scales[0]} = {scales[bad_scales[0]]})",
                      offset=w.off)
            row["scale_min"] = min(scales) if scales else None
            row["scale_max"] = max(scales) if scales else None
            w.off += 4 * n_scales
            if not w.need(n, f"tensor {k} int8 payload"):
                rep["tensors"].append(row)
                break
            payload = raw[w.off:w.off + n]
            n_m128 = payload.count(0x80)
            if n_m128:
                w.err(f"tensor {k}: {n_m128} int8 values are -128 "
                      "(quantizer range -127..127; corruption or "
                      "foreign quantizer)", offset=w.off)
            row["q_min"] = min(struct.unpack(f"<{n}b", payload)) \
                if n else None
            row["q_max"] = max(struct.unpack(f"<{n}b", payload)) \
                if n else None
            w.off += n
        else:
            w.err(f"tensor {k}: unknown kind {kind}",
                  offset=row["offset"])
            rep["tensors"].append(row)
            break
        rep["tensors"].append(row)

    if w.off != w.limit and not w.broken:
        if w.off < w.limit:
            w.err(f"{w.limit - w.off} trailing bytes after last "
                  f"tensor (payload ends {w.off}, file payload "
                  f"limit {w.limit})", offset=w.off)
        # w.off > limit already reported as truncation
    rep["payload_end"] = w.off
    rep["errors"], rep["warnings"] = w.errors, w.warnings
    rep["ok"] = not w.errors
    return rep


def _parse_expect_cfg(text):
    out = {}
    for part in text.split(","):
        k, _, v = part.partition("=")
        if k.strip() not in ("vocab", "d", "layers", "heads",
                             "ctx", "mlp"):
            raise ValueError(f"bad --expect-cfg key {k!r}")
        out[k.strip()] = int(v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("pack")
    ap.add_argument("--json", action="store_true",
                    help="full report JSON (incl. merges/tokens/"
                         "tensor table)")
    ap.add_argument("--expect-params", type=int)
    ap.add_argument("--expect-cfg",
                    help="e.g. vocab=771,d=224,layers=2,heads=7,"
                         "ctx=256,mlp=496")
    args = ap.parse_args(argv)
    try:
        expect = _parse_expect_cfg(args.expect_cfg) \
            if args.expect_cfg else None
        rep = inspect_pack(args.pack, expect_cfg=expect,
                           expect_params=args.expect_params)
    except (OSError, ValueError) as e:
        print(f"pack_inspect: {e}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(rep, indent=1))
    else:
        cfg = rep["cfg"] or {}
        print(f"{rep['path']}: {rep['magic']} {rep['size']} bytes "
              f"sha256={rep['sha256'][:16]}...")
        if cfg:
            print(f" cfg vocab={cfg['vocab']} d={cfg['d']} "
                  f"L={cfg['layers']} H={cfg['heads']} "
                  f"ctx={cfg['ctx']} mlp={cfg['mlp']} "
                  f"rope={cfg['rope']} tied={cfg['tied']} "
                  f"act={cfg['act']} rms={cfg['rms']} "
                  f"params={rep['params']}")
        if rep["merges"]:
            print(f" merges={rep['merges']['count']} "
                  f"tokens={rep['tokens']['count']} "
                  f"tensors={len(rep['tensors'])}")
        if rep["crc"]:
            print(f" crc32 stored={rep['crc']['stored']:#010x} "
                  f"computed={rep['crc']['computed']:#010x} "
                  f"{'OK' if rep['crc']['ok'] else 'MISMATCH'}")
        for wn in rep["warnings"]:
            print(f" WARNING @{wn['offset']}: {wn['warning']}")
        for er in rep["errors"]:
            print(f" ERROR @{er['offset']}: {er['error']}")
        print("VERDICT pack_inspect "
              + ("OK" if rep["ok"] else "CORRUPT/MISMATCH"))
    return 0 if rep["ok"] else 2


if __name__ == "__main__":
    sys.exit(main())
