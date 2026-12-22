"""Fast-trainer pieces shared by tok-ai-mini / rust-ai-mini (2026-12-22).

Local only. Pure helpers + a deterministic batch prefetcher; no
training math lives here, so wiring it in cannot change gradients.

Pieces:
- lr_scale_for_batch: LR guidance when batch changes from the
  tuned baseline (batch 8). sqrt scaling is the conservative
  default for Muon+AdamW at this scale; linear is the aggressive
  option; both capped so a typo cannot blow up a run.
- BatchPrefetcher: one producer thread builds batches ahead of
  the training loop. Batches are generated in exactly the same
  order (same RNG calls) as calling make_batch inline, so a
  prefetched run is bit-identical to a non-prefetched run given
  the same seed -- verified in tests.
- pack_sequences: pack variable-length token docs into fixed
  seq+1 rows with a separator, no padding waste. (Current
  trainers already sample contiguous spans from a doc-joined
  stream, i.e. implicit packing; this is for doc-list corpora
  such as phase-2 public data.)
- thread_env_guidance: OpenBLAS thread env for the AIO
  (i5-4590S, 4 cores). Must be set before numpy import.
"""
import math
import queue
import threading

import numpy as np

BASE_BATCH = 8


def lr_scale_for_batch(batch, base_batch=BASE_BATCH, mode="sqrt",
                       cap=4.0):
    """Multiplier for LR_BASE / MUON_LR at a new batch size.

    batch == base_batch -> 1.0 in every mode (baseline unchanged).
    sqrt:   sqrt(batch/base)   -- recommended default
    linear: batch/base         -- aggressive, watch loss first 50
    none:   1.0                -- same LR, more tokens/step only
    Capped at `cap` (and floored at 0.25) either way.
    """
    if batch <= 0 or base_batch <= 0:
        raise ValueError("batch sizes must be positive")
    ratio = batch / base_batch
    if mode == "sqrt":
        scale = math.sqrt(ratio)
    elif mode == "linear":
        scale = ratio
    elif mode == "none":
        scale = 1.0
    else:
        raise ValueError(f"unknown lr scale mode {mode!r}")
    return min(cap, max(0.25, scale))


def validate_batch(batch, seq, row_mix="legacy"):
    """Batch sane for the row mix: legacy even (half L2R/half FIM);
    cycle7 divisible by 4 (L2R2/SPM5/PSM1 per 8, round S)."""
    if row_mix == "cycle7":
        if batch < 4 or batch % 4:
            raise ValueError(
                f"cycle7 batch must divide by 4, got {batch}")
    elif row_mix in ("legacy", "psm_control"):
        if batch < 2 or batch % 2:
            raise ValueError(
                f"batch must be even and >=2 (half L2R/half FIM), got {batch}")
    else:
        raise ValueError(f"row_mix {row_mix!r}")
    if seq < 16:
        raise ValueError(f"seq too small: {seq}")
    return batch, seq


class BatchPrefetcher:
    """Deterministic look-ahead wrapper around a make_batch callable.

    make_batch() takes no arguments and returns (idx, tgt); it is
    called from a single producer thread, in order, so RNG state
    evolves exactly as inline calls would. depth=0 disables
    threading (inline). Exceptions in the producer re-raise in
    the consumer at the matching batch.
    """

    def __init__(self, make_batch, depth=2):
        self._make = make_batch
        self._depth = depth
        self._q = None
        self._thread = None
        self._stop = threading.Event()
        if depth > 0:
            self._q = queue.Queue(maxsize=depth)
            self._thread = threading.Thread(
                target=self._produce, daemon=True,
                name="batch-prefetch")
            self._thread.start()

    def _produce(self):
        while not self._stop.is_set():
            try:
                item = (True, self._make())
            except BaseException as exc:  # deliver to consumer
                item = (False, exc)
            while not self._stop.is_set():
                try:
                    self._q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
            if not item[0]:
                return

    def next(self):
        if self._q is None:
            return self._make()
        ok, item = self._q.get()
        if not ok:
            raise item
        return item

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def pack_sequences(docs, seq, sep_id, rng=None, shuffle=True):
    """Pack token docs into (n_rows, seq+1) int64 rows, no padding.

    Docs are joined with sep_id and sliced contiguously, so every
    position is a real training target (cross-doc positions see
    the separator, same convention as the current stream sampling).
    Returns rows suitable for idx=rows[:, :-1], tgt=rows[:, 1:].
    The final partial row is dropped.
    """
    docs = [np.asarray(d, dtype=np.int64) for d in docs if len(d)]
    if not docs:
        return np.empty((0, seq + 1), dtype=np.int64)
    if shuffle and rng is not None:
        order = rng.permutation(len(docs))
        docs = [docs[i] for i in order]
    stream = np.concatenate(
        [np.concatenate([d, [sep_id]]) for d in docs])
    n_rows = len(stream) // (seq + 1)
    return stream[:n_rows * (seq + 1)].reshape(n_rows, seq + 1)


def thread_env(cores=4):
    """Env dict to set BEFORE numpy import for OpenBLAS on AIO.

    i5-4590S = 4 physical cores, no hyperthreading headroom worth
    oversubscribing. OPENBLAS_NUM_THREADS=cores for GEMM;
    OMP/MKL pinned to match so nothing spawns a second pool;
    OPENBLAS_MAIN_FREE / affinity left alone (OpenBLAS defaults
    pin well enough; taskset is the stronger tool if wanted).
    """
    return {
        "OPENBLAS_NUM_THREADS": str(cores),
        "OMP_NUM_THREADS": str(cores),
        "MKL_NUM_THREADS": str(cores),
        "NUMEXPR_NUM_THREADS": str(cores),
    }


def thread_env_guidance(cores=4):
    env = thread_env(cores)
    lines = [f"{k}={v}" for k, v in env.items()]
    return (" ".join(lines)
            + "  # set before python3 starts (numpy reads at import);"
              f" {cores} = AIO physical cores, do not oversubscribe")
