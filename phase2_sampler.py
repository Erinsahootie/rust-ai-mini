"""Phase-2 mixed sampler: local Rust arrays + Strandset JSONL docs.

Local-only wiring (2026-12-22). No download, no training here: this
module only turns (a) the phase-1 per-repo token arrays and (b) the
JSONL docs emitted by phase2_strandset.py into training batches with
an exact long-run source mix (default 30% local / 70% Strandset by
row; every row is seq+1 tokens, so row share == position share).

Design decisions (the honest bits):
- Source assignment is quota-exact (cumulative rounding), shuffled
  within each batch, so a 10M-position run lands on 30/70 to within
  one row instead of binomial drift. Half of each batch is L2R, half
  is PSM FIM, exactly like phase 1 make_batch.
- Strandset docs are encoded once and concatenated with DOC_SEP into
  one train stream and one held stream. Held docs (split="held",
  crate-hash split from phase2_strandset) are NEVER sampled for
  training; they only feed held_windows() for eval. Duplicate
  sha256 across the file (or across splits) is refused: dedupe is
  phase2_strandset's job, and a dup here means contamination.
- L2R windows may cross DOC_SEP (same as local concatenated files).
- FIM is synthesised: a span window is drawn from the stream and the
  middle is chosen inside a single sep-free run, so the middle never
  crosses a doc boundary even though short docs (sample100 median
  ~101 est. tokens < 125 span) mean prefix/suffix often contain a
  neighbouring doc tail/head. That is deliberate: restricting FIM to
  docs >=125 tokens would bias FIM to the longest third of docs.
- Native FIM triples (kind="fim") are used as-is when
  prefix+middle+suffix >= seq-3 (truncated to fit, middle preserved
  first); shorter triples fall back into the doc stream as
  prefix+middle+suffix text. Counted in stats either way.
- Local rows keep phase-1 behaviour: repo drawn by target_shares
  (renormalised over repos with a usable train array), FIM span
  retries to avoid DOC_SEP entirely.

Round S (2026-12-22, local only, no training run): opt-in
row_mix="cycle7" implements the R-prereg recipe code owed --
per batch L2R 2 / SPM-FIM 5 / PSM-FIM 1 at batch8 (8/20/4 at
batch32), middle 12-43, min_ctx 20, middle-only loss weights
(middle+doc-sep targets x middle_weight=2.0, L2R weight 1),
block-aligned span picker when token pieces are supplied
(tier counted; no pieces -> tier "any"). make_batch then
returns (idx, tgt, loss_weights). Default row_mix="legacy" is
the old half-L2R/half-PSM, loss-everywhere, (idx, tgt) path,
unchanged including RNG order. Continuation-from-12k entry
(R2) is NOT implemented here.
"""
import json
from collections import Counter

import numpy as np

from bpe import BASE

DOC_SEP = BASE.index("\x00")
# FIM specials sit above the 768-token Rust BPE (train_rust.FimBPE).
PRE, SUF, MID = 768, 769, 770


def fim_params(seq):
    """(span, min_mid, max_mid, min_pre); seq=128 == phase-1 numbers."""
    span = seq - 3
    min_mid = max(4, span * 12 // 125)
    max_mid = max(min_mid, span * 43 // 125)
    min_pre = max(4, span * 20 // 125)
    return span, min_mid, max_mid, min_pre


def fim_from_span(span, rng, seq, specials=(PRE, SUF, MID, DOC_SEP)):
    """PSM row (len seq+1) from a sep-free span of len seq-3."""
    pre_id, suf_id, mid_id, sep = specials
    _, min_mid, max_mid, min_pre = fim_params(seq)
    mid_len = int(rng.integers(min_mid, max_mid + 1))
    pre_len = int(rng.integers(min_pre, len(span) - mid_len - min_pre + 1))
    return np.concatenate(
        [[pre_id], span[:pre_len], [suf_id], span[pre_len + mid_len:],
         [mid_id], span[pre_len:pre_len + mid_len],
         [sep]]).astype(np.int64)


def _sep_free_runs(span, sep):
    runs, start = [], None
    for i, t in enumerate(span):
        if t == sep:
            if start is not None:
                runs.append((start, i))
                start = None
        elif start is None:
            start = i
    if start is not None:
        runs.append((start, len(span)))
    return runs


def strand_fim_row(stream, rng, seq, specials=(PRE, SUF, MID, DOC_SEP)):
    """FIM row from the doc stream; middle inside one doc.

    Returns None if no usable window found (caller falls back to
    L2R and counts it) -- only possible on degenerate tiny streams.
    """
    pre_id, suf_id, mid_id, sep = specials
    span_len, min_mid, max_mid, min_pre = fim_params(seq)
    if len(stream) < span_len + 1:
        return None
    for _try in range(50):
        s = int(rng.integers(0, len(stream) - span_len))
        span = stream[s:s + span_len]
        runs = [(a, b) for a, b in _sep_free_runs(span, sep)
                if b - a >= min_mid]
        if not runs:
            continue
        # weight runs by length: longer docs host more middles
        weights = np.array([b - a for a, b in runs], dtype=np.float64)
        a, b = runs[int(rng.choice(len(runs), p=weights / weights.sum()))]
        mid_len = int(rng.integers(min_mid,
                                   min(max_mid, b - a) + 1))
        lo = max(a, min_pre)
        hi = min(b - mid_len, span_len - mid_len - min_pre)
        if hi < lo:
            continue
        pre_len = int(rng.integers(lo, hi + 1))
        return np.concatenate(
            [[pre_id], span[:pre_len], [suf_id],
             span[pre_len + mid_len:], [mid_id],
             span[pre_len:pre_len + mid_len],
             [sep]]).astype(np.int64)
    return None


def _fit_native(prefix, suffix, middle, seq, specials, fmt="psm"):
    pre_id, suf_id, mid_id, sep = specials
    span_len, min_mid, _, _ = fim_params(seq)
    if len(prefix) + len(suffix) + len(middle) < span_len:
        return None
    if len(middle) < 1:
        return None
    mid_take = min(len(middle), max(min_mid, span_len // 3))
    rest = span_len - mid_take
    pre_take = min(len(prefix), rest // 2)
    suf_take = min(len(suffix), rest - pre_take)
    pre_take = min(len(prefix), rest - suf_take)
    mid_take = min(len(middle), span_len - pre_take - suf_take)
    if pre_take + suf_take + mid_take < span_len:
        return None
    pre = prefix[len(prefix) - pre_take:] if pre_take else []
    suf = suffix[:suf_take]
    mid = middle[:mid_take]
    if fmt == "psm":
        parts = [[pre_id], pre, [suf_id], suf, [mid_id], mid]
    elif fmt == "spm":
        parts = [[suf_id], suf, [pre_id], pre, [mid_id], mid]
    else:
        raise ValueError(f"fmt {fmt!r}")
    row = np.concatenate(parts + [[sep]]).astype(np.int64)
    return row, mid_take


def fit_native_fim(prefix, suffix, middle, seq,
                   specials=(PRE, SUF, MID, DOC_SEP)):
    """Native triple -> PSM row len seq+1, or None if too short.

    Truncation keeps the middle first (up to a third of the span,
    then more if prefix/suffix are short), prefix from the left
    (keep the part nearest the middle), suffix from the right.
    """
    got = _fit_native(prefix, suffix, middle, seq, specials, "psm")
    return None if got is None else got[0]


def fit_native_fim_w(prefix, suffix, middle, seq,
                     specials=(PRE, SUF, MID, DOC_SEP), fmt="psm",
                     middle_weight=2.0):
    """fit_native_fim + middle-only weights -> (row, weights)|None."""
    got = _fit_native(prefix, suffix, middle, seq, specials, fmt)
    if got is None:
        return None
    row, mid_take = got
    return row, middle_only_weights(seq, mid_take, middle_weight)


def middle_only_weights(seq, mid_len, middle_weight=2.0):
    """Weights over target positions (len seq): middle+doc-sep only.

    FIM rows end ...MID middle DOC_SEP, so the weighted targets
    are exactly the last mid_len+1 positions, in either format.
    """
    if middle_weight <= 0:
        raise ValueError(f"middle_weight {middle_weight} <= 0")
    if not 1 <= mid_len < seq:
        raise ValueError(f"mid_len {mid_len} for seq {seq}")
    w = np.zeros(seq, dtype=np.float64)
    w[seq - (mid_len + 1):] = float(middle_weight)
    return w


# --- round S: cycle7 row mix -------------------------------------

CYCLE7_MIN_MID, CYCLE7_MAX_MID, CYCLE7_MIN_CTX = 12, 43, 20


def row_kinds(batch, row_mix="legacy"):
    """Deterministic per-row kinds, order L2R, SPM, PSM.

    legacy: half L2R / half PSM (phase-1/phase-2 as before).
    psm_control (round U, R2 control): same kinds as legacy;
    the caller (train_rust local make_batch) gives it cycle7
    span geometry + loss-everywhere weights, so the control
    matches the bundle on seq/steps/spans and differs only in
    mix/format/loss. Local-only; MixedSampler refuses it.
    cycle7 (R prereg): L2R 1/4, FIM 3/4 split SPM 5/6 / PSM 1/6
    -- batch8 = 2/5/1, batch32 = 8/20/4. Batch must divide by 4
    so the prereg counts are exact, never rounded drift.
    """
    if row_mix in ("legacy", "psm_control"):
        if batch < 2 or batch % 2:
            raise ValueError(f"legacy batch must be even >=2: {batch}")
        return ["l2r"] * (batch // 2) + ["psm"] * (batch - batch // 2)
    if row_mix == "cycle7":
        if batch < 4 or batch % 4:
            raise ValueError(
                f"cycle7 batch must divide by 4 (2/5/1 per 8): {batch}")
        n_l2r = batch // 4
        n_fim = batch - n_l2r
        n_spm = int(round(n_fim * 5 / 6))
        return (["l2r"] * n_l2r + ["spm"] * n_spm
                + ["psm"] * (n_fim - n_spm))
    raise ValueError(f"row_mix {row_mix!r} not legacy|cycle7|psm_control")


def sample_block_span(span, tokens, rng, min_ctx=CYCLE7_MIN_CTX,
                      min_mid=CYCLE7_MIN_MID, max_mid=CYCLE7_MAX_MID,
                      sep=DOC_SEP):
    """(pre_len, mid_len, tier) block/line/any picker for Rust.

    Port of tok cycle7_prep.sample_block_span: middle starts at a
    line's first code token, ends at a line's last, brace depth
    equal at both cuts (tier block), else line-aligned, else any.
    Middle never contains DOC_SEP. tokens = BPE pieces by id.
    """
    n = len(span)
    if n < 2 * min_ctx + min_mid:
        raise ValueError(f"span {n} too short for min_ctx {min_ctx}")
    ws_nl = [tokens[t].strip() == "" and "\n" in tokens[t]
             for t in span]
    depth = np.zeros(n + 1, dtype=np.int64)
    for i, t in enumerate(span):
        piece = tokens[t]
        depth[i + 1] = depth[i] + piece.count("{") - piece.count("}")
    sep_at = np.zeros(n + 1, dtype=np.int64)
    sep_at[1:] = np.cumsum([1 if t == sep else 0 for t in span])
    starts = [i for i in range(min_ctx, n - min_ctx - min_mid + 1)
              if ws_nl[i - 1] and not ws_nl[i]]
    block, line = [], []
    for st in starts:
        for e in range(st + min_mid,
                       min(st + max_mid, n - min_ctx) + 1):
            if not (e == n or ws_nl[e]):
                continue
            if sep_at[e] - sep_at[st]:
                continue
            line.append((st, e - st))
            if depth[st] == depth[e]:
                block.append((st, e - st))
    for tier, cands in (("block", block), ("line", line)):
        if cands:
            pre_len, mid_len = cands[int(rng.integers(len(cands)))]
            return pre_len, mid_len, tier
    for _try in range(50):
        mid_len = int(rng.integers(min_mid, max_mid + 1))
        pre_len = int(rng.integers(min_ctx, n - mid_len - min_ctx + 1))
        if not (span[pre_len:pre_len + mid_len] == sep).any():
            return pre_len, mid_len, "any"
    raise ValueError("no sep-free middle in span")


def assemble_fim(span, pre_len, mid_len, fmt,
                 specials=(PRE, SUF, MID, DOC_SEP)):
    """Span + cut -> FIM row len(span)+4 in psm|spm order."""
    pre_id, suf_id, mid_id, sep = specials
    prefix, middle = span[:pre_len], span[pre_len:pre_len + mid_len]
    suffix = span[pre_len + mid_len:]
    if fmt == "psm":
        parts = [[pre_id], prefix, [suf_id], suffix, [mid_id], middle]
    elif fmt == "spm":
        parts = [[suf_id], suffix, [pre_id], prefix, [mid_id], middle]
    else:
        raise ValueError(f"fmt {fmt!r}")
    return np.concatenate(parts + [[sep]]).astype(np.int64)


def fim_row_and_weights(span, rng, seq, specials=(PRE, SUF, MID, DOC_SEP),
                        fmt="spm", tokens=None, middle_weight=2.0):
    """Cycle7 FIM row from a span of len seq-3.

    Middle 12-43 / min_ctx 20 at any seq (128 or 256 -- prereg
    geometry, not fim_params scaling). Returns (row, weights,
    tier). Block-aligned iff tokens supplied.
    """
    if len(span) != seq - 3:
        raise ValueError(f"span {len(span)} != seq-3 {seq - 3}")
    if tokens is not None:
        pre_len, mid_len, tier = sample_block_span(
            span, tokens, rng, sep=specials[3])
    else:
        mid_len = int(rng.integers(CYCLE7_MIN_MID, CYCLE7_MAX_MID + 1))
        pre_len = int(rng.integers(
            CYCLE7_MIN_CTX, len(span) - mid_len - CYCLE7_MIN_CTX + 1))
        tier = "any"
    row = assemble_fim(span, pre_len, mid_len, fmt, specials)
    return row, middle_only_weights(seq, mid_len, middle_weight), tier


def strand_fim_row_w(stream, rng, seq,
                     specials=(PRE, SUF, MID, DOC_SEP), fmt="spm",
                     tokens=None, middle_weight=2.0):
    """Cycle7 strand FIM (row, weights, tier) or None.

    Middle 12-43 inside one doc (sep-free), prefix/suffix context
    >=20 in span coordinates; block tier attempted when tokens
    supplied and its middle is sep-free, else run-weighted any.
    """
    span_len = seq - 3
    if len(stream) < span_len + 1:
        return None
    sep = specials[3]
    for _try in range(50):
        st = int(rng.integers(0, len(stream) - span_len))
        span = stream[st:st + span_len]
        if tokens is not None:
            try:
                pre_len, mid_len, tier = sample_block_span(
                    span, tokens, rng, sep=sep)
            except ValueError:
                continue
            if tier != "any":
                row = assemble_fim(span, pre_len, mid_len, fmt, specials)
                return (row, middle_only_weights(
                    seq, mid_len, middle_weight), tier)
            # tier any from picker already sep-checked; use it
            row = assemble_fim(span, pre_len, mid_len, fmt, specials)
            return (row, middle_only_weights(
                seq, mid_len, middle_weight), tier)
        runs = [(a, b) for a, b in _sep_free_runs(span, sep)
                if b - a >= CYCLE7_MIN_MID]
        if not runs:
            continue
        weights = np.array([b - a for a, b in runs], dtype=np.float64)
        a, b = runs[int(rng.choice(len(runs), p=weights / weights.sum()))]
        mid_len = int(rng.integers(
            CYCLE7_MIN_MID, min(CYCLE7_MAX_MID, b - a) + 1))
        lo = max(a, CYCLE7_MIN_CTX)
        hi = min(b - mid_len, span_len - mid_len - CYCLE7_MIN_CTX)
        if hi < lo:
            continue
        pre_len = int(rng.integers(lo, hi + 1))
        row = assemble_fim(span, pre_len, mid_len, fmt, specials)
        return (row, middle_only_weights(seq, mid_len, middle_weight),
                "any")
    return None


def held_windows_for(held_docs_tokens, window=128, cap_tokens=30000):
    """Deterministic per-doc eval windows [(doc_index, ids array)].

    Docs in file order, chunked to <=window tokens (never crossing
    a doc boundary, so DOC_SEP is never a scored target), total
    tokens considered capped at cap_tokens. Length-1 windows are
    kept so short docs are counted, not silently dropped.
    phase2_eval.eval_strand_held is the scorer.
    """
    if window < 2:
        raise ValueError(f"window {window} < 2")
    if cap_tokens < 0:
        raise ValueError(f"cap_tokens {cap_tokens} < 0")
    out, used = [], 0
    for di, doc in enumerate(held_docs_tokens):
        if used >= cap_tokens:
            break
        doc = np.asarray(doc, dtype=np.int64)[:cap_tokens - used]
        used += len(doc)
        for s in range(0, len(doc), window):
            out.append((di, doc[s:s + window]))
    return out


class StrandData:
    def __init__(self, train_stream, held_stream, native_fim, stats,
                 held_docs_tokens=()):
        self.train_stream = train_stream      # int32, DOC_SEP-joined
        self.held_stream = held_stream        # never trained on
        self.native_fim = native_fim          # [(pre, suf, mid)] train
        self.stats = stats
        # per-doc held tokens (no DOC_SEP): the eval surface.
        # held_stream alone would force scoring across doc joins.
        self.held_docs_tokens = [np.asarray(d, dtype=np.int64)
                                 for d in held_docs_tokens]

    def held_windows(self, seq=128, cap=30000):
        """Per-doc held windows for phase2_eval (see held_windows_for)."""
        return held_windows_for(self.held_docs_tokens, seq, cap)


def load_strandset_jsonl(path, encode, specials=(PRE, SUF, MID, DOC_SEP)):
    """JSONL docs -> StrandData. encode: text -> list[int].

    Refuses: bad split/kind, missing code/triple, duplicate sha256
    (within or across splits), empty train split.
    """
    sep = specials[3]
    train_parts, held_parts, native = [], [], []
    seen_sha = {}
    stats = Counter()
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            doc = json.loads(line)
            split, kind = doc.get("split"), doc.get("kind")
            if split not in ("train", "held"):
                raise ValueError(f"{path}:{lineno} bad split {split!r}")
            if kind not in ("doc", "fim"):
                raise ValueError(f"{path}:{lineno} bad kind {kind!r}")
            sha = doc.get("sha256")
            if sha:
                if sha in seen_sha:
                    raise ValueError(
                        f"{path}:{lineno} duplicate sha256 "
                        f"(first at line {seen_sha[sha]}): dedupe / "
                        f"contamination guard")
                seen_sha[sha] = lineno
            stats[f"{split}_{kind}"] += 1
            if kind == "fim":
                pre = encode(doc.get("prefix", ""))
                suf = encode(doc.get("suffix", ""))
                mid = encode(doc.get("middle", ""))
                if not mid:
                    raise ValueError(f"{path}:{lineno} fim empty middle")
                if split == "train":
                    native.append((np.array(pre, dtype=np.int64),
                                   np.array(suf, dtype=np.int64),
                                   np.array(mid, dtype=np.int64)))
                # held triples also join the held stream as text so
                # held eval sees them; train triples join via the
                # sampler only if too short for a native row (the
                # sampler decides per seq, so keep them out here and
                # let it add short ones -- see MixedSampler).
                if split == "held":
                    held_parts.append(pre + mid + suf)
            else:
                code = doc.get("code")
                if not code:
                    raise ValueError(f"{path}:{lineno} doc missing code")
                ids = encode(code)
                (train_parts if split == "train"
                 else held_parts).append(ids)
    if not train_parts and not native:
        raise ValueError(f"{path}: no train docs")

    def join(parts):
        out = []
        for ids in parts:
            out.extend(ids)
            out.append(sep)
        return np.array(out, dtype=np.int32)

    stats["train_docs"] = len(train_parts)
    stats["held_docs"] = len(held_parts)
    stats["native_fim_train"] = len(native)
    data = StrandData(join(train_parts), join(held_parts), native,
                      dict(stats), held_docs_tokens=held_parts)
    data.stats["train_tokens"] = int(len(data.train_stream))
    data.stats["held_tokens"] = int(len(data.held_stream))
    return data


class MixedSampler:
    """make_batch-compatible: sampler(rng, batch, seq) -> (idx, tgt).

    local_arrays: {repo: {"train": np.array}} (phase-1 shape) or
    {repo: np.array}. Repos with only held/probe splits (e.g. the
    RustV probe) have no train array and are skipped, never sampled.
    local_shares: {repo: share} (target_shares).
    """

    def __init__(self, local_arrays, local_shares, strand,
                 local_share=0.3, specials=(PRE, SUF, MID, DOC_SEP),
                 row_mix="legacy", middle_weight=2.0, tokens=None):
        if row_mix not in ("legacy", "cycle7"):
            raise ValueError(f"row_mix {row_mix!r}")
        if middle_weight <= 0:
            raise ValueError(f"middle_weight {middle_weight} <= 0")
        self.row_mix = row_mix
        self.middle_weight = float(middle_weight)
        self.tokens = tokens  # BPE pieces for block spans, or None
        if not 0.0 <= local_share <= 1.0:
            raise ValueError(f"local_share {local_share} not in [0,1]")
        self.local_share = float(local_share)
        self.specials = specials
        self.strand = strand
        self.arrays = {}
        for repo, splits in local_arrays.items():
            # encode_all returns every split a repo has; probe/held-
            # only repos (RustV) have no "train" key. Skip those --
            # they must never be sampled for training anyway.
            arr = splits.get("train") if isinstance(splits, dict) \
                else splits
            if arr is not None and len(arr) > 0:
                self.arrays[repo] = arr
        repos = [r for r in local_shares
                 if local_shares[r] > 0 and r in self.arrays]
        if local_share > 0 and not repos:
            raise ValueError("local_share>0 but no usable local arrays")
        if local_share < 1 and strand is None:
            raise ValueError("local_share<1 but no Strandset data")
        probs = np.array([local_shares[r] for r in repos],
                         dtype=np.float64)
        self.repos = repos
        self.probs = probs / probs.sum() if len(probs) else probs
        self.rows_emitted = 0
        self.local_emitted = 0
        self.counts = Counter()
        self._native_cache = {}

    def _native_rows_w(self, seq, fmt):
        """Cycle7 native triples fitted in fmt order, with weights."""
        key = (seq, fmt)
        if key in self._native_cache:
            return self._native_cache[key]
        rows = []
        for pre, suf, mid in self.strand.native_fim:
            got = fit_native_fim_w(pre, suf, mid, seq, self.specials,
                                   fmt=fmt,
                                   middle_weight=self.middle_weight)
            if got is not None:
                rows.append(got)
        self._native_cache[key] = rows
        return rows

    def _native_rows(self, seq):
        """Native triples that fit this seq; short ones join stream."""
        if seq in self._native_cache:
            return self._native_cache[seq]
        rows, short = [], []
        for pre, suf, mid in self.strand.native_fim:
            row = fit_native_fim(pre, suf, mid, seq, self.specials)
            if row is None:
                short.append(np.concatenate([pre, mid, suf]))
            else:
                rows.append(row)
        if short:
            extra = []
            for ids in short:
                extra.extend(ids.tolist())
                extra.append(self.specials[3])
            self.strand.train_stream = np.concatenate(
                [self.strand.train_stream,
                 np.array(extra, dtype=np.int32)])
            self.strand.stats["native_fim_short_to_stream"] = len(short)
            self.strand.stats["train_tokens"] = int(
                len(self.strand.train_stream))
        self.strand.stats["native_fim_usable"] = len(rows)
        self._native_cache[seq] = rows
        return rows

    def _local_row(self, rng, seq, fim):
        span_len = seq - 3
        repo = self.repos[int(rng.choice(len(self.repos),
                                         p=self.probs))]
        arr = self.arrays[repo]
        if len(arr) <= seq + 1:
            raise ValueError(f"local array {repo} too short: {len(arr)}")
        if not fim:
            s = int(rng.integers(0, len(arr) - seq))
            return np.asarray(arr[s:s + seq + 1], dtype=np.int64)
        span = None
        for _try in range(20):
            s = int(rng.integers(0, len(arr) - span_len))
            cand = np.asarray(arr[s:s + span_len], dtype=np.int64)
            if not (cand == self.specials[3]).any():
                span = cand
                break
        if span is None:
            span = cand  # phase-1 behaviour: last try wins
            self.counts["local_fim_sep_span"] += 1
        return fim_from_span(span, rng, seq, self.specials)

    def _strand_row(self, rng, seq, fim):
        stream = self.strand.train_stream
        if fim:
            native = self._native_rows(seq)
            # native triples share the FIM half in proportion to
            # their count vs stream windows is over-engineering for
            # a source with ~0 native triples; take them with
            # probability native/(native+64) capped at 0.5.
            if native and rng.random() < min(
                    0.5, len(native) / (len(native) + 64)):
                self.counts["strand_native_fim"] += 1
                return native[int(rng.integers(0, len(native)))].copy()
            row = strand_fim_row(stream, rng, seq, self.specials)
            if row is not None:
                self.counts["strand_fim_synth"] += 1
                return row
            self.counts["strand_fim_fallback_l2r"] += 1
        if len(stream) <= seq + 1:
            raise ValueError(
                f"Strandset train stream too short: {len(stream)} "
                f"tokens for seq {seq}")
        s = int(rng.integers(0, len(stream) - seq))
        return stream[s:s + seq + 1].astype(np.int64)

    def _local_row_w(self, rng, seq, kind):
        if kind == "l2r":
            return self._local_row(rng, seq, False), np.ones(seq), None
        span_len = seq - 3
        repo = self.repos[int(rng.choice(len(self.repos),
                                         p=self.probs))]
        arr = self.arrays[repo]
        if len(arr) <= seq + 1:
            raise ValueError(f"local array {repo} too short: {len(arr)}")
        span = None
        for _try in range(20):
            st = int(rng.integers(0, len(arr) - span_len))
            cand = np.asarray(arr[st:st + span_len], dtype=np.int64)
            if not (cand == self.specials[3]).any():
                span = cand
                break
        if span is None:
            span = cand
            self.counts["local_fim_sep_span"] += 1
        return fim_row_and_weights(
            span, rng, seq, self.specials, fmt=kind,
            tokens=self.tokens, middle_weight=self.middle_weight)

    def _strand_row_w(self, rng, seq, kind):
        if kind == "l2r":
            return self._strand_row(rng, seq, False), np.ones(seq), None
        native = self._native_rows_w(seq, kind)
        if native and rng.random() < min(
                0.5, len(native) / (len(native) + 64)):
            self.counts["strand_native_fim"] += 1
            row, w = native[int(rng.integers(0, len(native)))]
            return row.copy(), w.copy(), "native"
        got = strand_fim_row_w(
            self.strand.train_stream, rng, seq, self.specials,
            fmt=kind, tokens=self.tokens,
            middle_weight=self.middle_weight)
        if got is not None:
            self.counts["strand_fim_synth"] += 1
            return got
        self.counts["strand_fim_fallback_l2r"] += 1
        return self._strand_row(rng, seq, False), np.ones(seq), "fallback"

    def _make_batch_cycle7(self, rng, batch, seq):
        kinds = row_kinds(batch, "cycle7")
        target_local = int(round(
            (self.rows_emitted + batch) * self.local_share))
        n_local = target_local - self.local_emitted
        is_local = np.zeros(batch, dtype=bool)
        if n_local:
            is_local[rng.permutation(batch)[:n_local]] = True
        rows, weights = [], []
        for i, kind in enumerate(kinds):
            src = "local" if is_local[i] else "strand"
            row, w, tier = (self._local_row_w(rng, seq, kind)
                            if is_local[i]
                            else self._strand_row_w(rng, seq, kind))
            rows.append(row); weights.append(w)
            self.counts[f"{src}_{kind}"] += 1
            # legacy-shaped counters stay meaningful too
            self.counts[f"{src}_fim" if kind != "l2r"
                        else f"{src}_l2r"] += 1
            if tier:
                self.counts[f"tier_{tier}"] += 1
        self.rows_emitted += batch
        self.local_emitted += n_local
        rows = np.stack(rows)
        assert rows.shape == (batch, seq + 1)
        return rows[:, :-1], rows[:, 1:], np.stack(weights)

    def make_batch(self, rng, batch, seq):
        if seq < 16:
            raise ValueError(f"seq too small: {seq}")
        if self.row_mix == "cycle7":
            return self._make_batch_cycle7(rng, batch, seq)
        # quota-exact local count for this batch (cumulative)
        target_local = int(round(
            (self.rows_emitted + batch) * self.local_share))
        n_local = target_local - self.local_emitted
        is_local = np.zeros(batch, dtype=bool)
        if n_local:
            is_local[rng.permutation(batch)[:n_local]] = True
        rows = []
        for i in range(batch):
            fim = i >= batch // 2
            if is_local[i]:
                rows.append(self._local_row(rng, seq, fim))
                self.counts["local_fim" if fim else "local_l2r"] += 1
            else:
                rows.append(self._strand_row(rng, seq, fim))
                self.counts["strand_fim" if fim else "strand_l2r"] += 1
        self.rows_emitted += batch
        self.local_emitted += n_local
        rows = np.stack(rows)
        assert rows.shape == (batch, seq + 1)
        return rows[:, :-1], rows[:, 1:]

    def stats(self):
        return dict(
            row_mix=self.row_mix,
            middle_weight=self.middle_weight,
            block_aligned=self.tokens is not None,
            local_share_target=self.local_share,
            rows_emitted=self.rows_emitted,
            local_rows=self.local_emitted,
            strand_rows=self.rows_emitted - self.local_emitted,
            local_share_realized=(
                round(self.local_emitted / self.rows_emitted, 4)
                if self.rows_emitted else None),
            counts=dict(self.counts),
            local_repos=dict(zip(self.repos,
                                 np.round(self.probs, 4).tolist())),
            strand=self.strand.stats if self.strand else None)
