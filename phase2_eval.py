"""Strandset held-out eval for phase-2 receipts (local, 2026-12-22).

Round E wiring: the crate-hash held docs loaded by
phase2_sampler.load_strandset_jsonl are never sampled for training;
this module scores them and returns a receipt-ready dict, so both
the tiny dry run (phase2_train.py) and a real phase-2 run
(train_rust.py --phase2-jsonl) report Strandset held bpc next to --
never folded into -- the phase-1 local held bpc (different corpus,
different difficulty; mixing them would move the phase-1 number
Erin compares runs by).

Why not train_rust.eval_bpc on strand.held_stream? That scorer uses
non-overlapping ctx=256 windows over a concatenated stream, so it
(a) returns None on the sample100 held set (116 tokens < 257) --
exactly the dry-run case that must still produce a receipt number,
and (b) scores across DOC_SEP doc boundaries on big held sets.
Here each held doc is chunked separately into <=window-token
forwards (default window=128, the trained seq; capped at cfg ctx),
the first token of each chunk is context-only (unscored), and
DOC_SEP / FIM-special targets are skipped and counted, never
scored. Cost of chunking: ~1 unscored token per window boundary
(~0.8% at window=128), slightly pessimistic vs a sliding window;
deterministic and doc-clean, which matters more for a receipt.

Empty / 1-token held sets return bits_per_char=None with a reason,
never a fake 0.0. A uniform-model baseline bpc is included so a
2-step dry-run number can be sanity-read (near uniform = wiring
proof only, not quality).
"""
import math

import numpy as np

from phase2_sampler import DOC_SEP, MID, PRE, SUF, held_windows_for

SKIP_TARGETS = {DOC_SEP, PRE, SUF, MID}


def held_windows(strand, window=128, cap_tokens=30000):
    """Per-doc held windows; see phase2_sampler.held_windows_for."""
    return held_windows_for(strand.held_docs_tokens, window,
                            cap_tokens)


def eval_strand_held(p32, bpe, strand, cfg, forward_fn,
                     window=128, cap_tokens=30000):
    """Score Strandset held docs. Returns a JSON-ready dict.

    p32/cfg/forward_fn are injected (train_rust.CFG + model2.forward
    in real runs) so tests can use stub logits and exact bpc math.
    forward_fn(p, cfg, idx[None]) -> (logits, ...) with
    logits[0][j] predicting token j+1, model2.forward's shape.
    """
    window = min(int(window), int(cfg["ctx"]))
    windows = held_windows(strand, window, cap_tokens)
    tok_lens = np.array([len(t) for t in bpe.tokens])
    tot_nll, tot_tok, tot_chars, skipped = 0.0, 0, 0, 0
    docs_scored = set()
    for di, win in windows:
        if len(win) < 2:
            continue
        logits = forward_fn(p32, cfg, win[None])[0][0]
        for j in range(len(win) - 1):
            tgt = int(win[j + 1])
            if tgt in SKIP_TARGETS:
                skipped += 1
                continue
            lg = logits[j].astype(np.float64)
            lg = lg - lg.max()
            logp = lg - math.log(float(np.exp(lg).sum()))
            tot_nll += -float(logp[tgt])
            tot_tok += 1
            tot_chars += int(tok_lens[tgt])
            docs_scored.add(di)
    total_held = int(sum(len(d) for d in strand.held_docs_tokens))
    considered = int(sum(len(w) for _, w in windows))
    out = dict(
        source="strandset_held_crate_hash_split",
        never_trained_on=True,
        held_docs=int(len(strand.held_docs_tokens)),
        held_docs_scored=int(len(docs_scored)),
        held_tokens_total=total_held,
        held_tokens_considered=considered,
        truncated=bool(considered < total_held),
        window=window, cap_tokens=int(cap_tokens),
        windows=int(len(windows)),
        eval_tokens=int(tot_tok), eval_chars=int(tot_chars),
        skipped_special_targets=int(skipped),
        bits_per_char=None, nll_per_token=None,
        uniform_bits_per_char=None,
        note="per-doc windows, first token of each window "
             "context-only, DOC_SEP/FIM targets skipped; NOT "
             "folded into phase-1 overall_held")
    if tot_tok == 0 or tot_chars == 0:
        out["reason"] = ("no scorable held tokens (empty or "
                         "1-token held docs); bpc is None, not 0")
        return out
    out["bits_per_char"] = round(tot_nll / math.log(2) / tot_chars, 4)
    out["nll_per_token"] = round(tot_nll / tot_tok, 4)
    out["uniform_bits_per_char"] = round(
        math.log2(int(cfg["vocab"])) * tot_tok / tot_chars, 4)
    return out
