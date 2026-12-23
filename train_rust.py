"""rust-ai-mini phase 1: local-only 1M Rust autocomplete proof.

Clone of tok-ai-mini cycle-6 machinery (Rust BPE 768 + 3 FIM
specials = vocab771, tied+RoPE L2 d224 heads7 mlp496 ctx256,
exactly 1,024,000 params, Muon+AdamW(beta2=0.95,WD=0.1)+WSD,
half of each batch PSM fill-in-the-middle), trained on canonical
local Rust only (corpus.py manifest: 665 unique .rs, 26.56M chars,
Pluto sampling share capped at 30%, held-out by file stratified by
repo, RustV whole-repo probe excluded from training).

Step budget: 600 steps x batch 8 x seq 128 = 614,400 token
positions, identical to Tok cycle 6. Against ~8M unique train
tokens that is roughly 0.07 epoch -- a proof that the pipeline
learns Rust surface patterns, NOT a converged model. Phase 2
(public permissive mix, more epochs / 10M rung) is Erin's call;
dataset ranking in README.md. Nothing pushed, weights gitignored,
no repo created (Erin creates repos herself).

Tokenizer: BPE trained on a 2.5M-char stratified sample of train
files (target-share proportional, deterministic shuffle), cached
in tokenizer/. Encoded corpora cached in encoded/ (gitignored),
keyed by manifest+merges hash. BPE base alphabet is printable
ASCII + newline + \\x00; non-ASCII (unicode in comments/strings)
sanitizes to space and tabs to two spaces -- lossy, documented.

Usage:
  python3 train_rust.py --steps 600 --batch 8 --seq 128 [--resume]
Writes rust_phase1_receipt.json + weights_rust_phase1.bin
(gitignored) + checkpoints/rust_phase1.npz (gitignored).
"""
import argparse, difflib, hashlib, json, os, pickle, re, time

import numpy as np

from bpe import BASE, BPE, sanitize, train_bpe
from corpus import WORKSPACE, build_manifest, load_texts
from model2 import backward, export2, forward, init_params, load2
from optim import is_hidden, newton_schulz, wsd_lr
from fasttrain import (BatchPrefetcher, lr_scale_for_batch,
                       thread_env_guidance, validate_batch)

SEED = 20261222
TARGET = 1024000
CFG = dict(vocab=771, d=224, layers=2, heads=7, ctx=256, mlp=496,
           rope=1, tied=1, act="relu", rms=0)
LR_BASE, MUON_LR, WD = 2e-3, 0.02, 0.1
FIM_SPECIALS = ["<fim_pre>", "<fim_suf>", "<fim_mid>"]
BPE_VOCAB = 768
PRE, SUF, MID = BPE_VOCAB, BPE_VOCAB + 1, BPE_VOCAB + 2
DOC_SEP = BASE.index("\x00")
FIM_SPAN = 125
PROGRESS = "checkpoints/rust_phase1_progress.pkl"
# Round U (R2 continuation): outputs a continuation may NEVER
# write. The 12k AIO checkpoint lives at PROGRESS; its weights/
# receipt/npz siblings are equally protected, as is phase-2
# progress. A continuation reads its source, writes only its
# own tagged namespace, and refuses (before any training) if
# any output resolves onto a protected path, onto the source,
# or onto another output.
PROTECTED_OUTPUTS = (
    PROGRESS, "weights_rust_phase1.bin", "rust_phase1_receipt.json",
    "checkpoints/rust_phase1.npz", "checkpoints/phase2_progress.pkl",
)
_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,40}$")


def _real(path):
    return os.path.realpath(os.path.expanduser(str(path)))


def plan_continuation(source, tag=None, row_mix="cycle7",
                      weights=None, receipt=None, progress=None,
                      npz=None, phase2_jsonl=None):
    """Pure path plan for a continuation. No file writes.

    Arms: R2 local-only (cycle7 bundle / psm_control matched
    control; default tags r2_cycle7 / r2_psm_control) and the
    phase-2 data arm (--phase2-jsonl given: legacy half-L2R/
    half-PSM or cycle7 via MixedSampler, default tag
    phase2_github; psm_control is local-only, refused there).
    Explicit outputs are honoured only if they pass the same
    no-clobber checks. Raises ValueError on any protected/
    source/duplicate output or bad tag."""
    if phase2_jsonl:
        if row_mix not in ("legacy", "cycle7"):
            raise ValueError(
                f"phase2 continuation row_mix {row_mix!r}: "
                "MixedSampler arms are legacy or cycle7 "
                "(psm_control is the local-only R2 control)")
        default_tag = "phase2_github"
    else:
        if row_mix not in ("cycle7", "psm_control"):
            raise ValueError(
                f"continuation row_mix {row_mix!r}: R2 arms are "
                "cycle7 (bundle) or psm_control (matched control)")
        default_tag = f"r2_{row_mix}"
    tag = default_tag if tag is None else tag
    if not _TAG_RE.match(tag):
        raise ValueError(f"continue tag {tag!r}: [a-z0-9_-], <=41")
    plan = dict(
        source=str(source), tag=tag, row_mix=row_mix,
        phase2_jsonl=str(phase2_jsonl) if phase2_jsonl else None,
        progress=progress or f"checkpoints/{tag}_progress.pkl",
        weights=weights or f"weights_rust_{tag}.bin",
        receipt=receipt or f"rust_{tag}_receipt.json",
        npz=npz or f"checkpoints/rust_{tag}.npz")
    protected = {_real(x) for x in PROTECTED_OUTPUTS}
    protected_names = {os.path.basename(x) for x in PROTECTED_OUTPUTS}
    seen = {}
    for key in ("progress", "weights", "receipt", "npz"):
        rp = _real(plan[key])
        if rp == _real(source):
            raise ValueError(f"{key} output {plan[key]} is the "
                             "continuation source; refusing")
        if rp in protected or os.path.basename(rp) in protected_names:
            raise ValueError(f"{key} output {plan[key]} is a "
                             "protected phase-1/phase-2 path; refusing")
        if rp in seen:
            raise ValueError(f"{key} output {plan[key]} duplicates "
                             f"{seen[rp]} output; refusing")
        seen[rp] = key
    return plan


def _check_tagged_outputs(plan, source=None):
    protected = {_real(x) for x in PROTECTED_OUTPUTS}
    protected_names = {os.path.basename(x) for x in PROTECTED_OUTPUTS}
    seen = {}
    for key in ("progress", "weights", "receipt", "npz"):
        rp = _real(plan[key])
        if source and rp == _real(source):
            raise ValueError(f"{key} output {plan[key]} is the "
                             "continuation source; refusing")
        if rp in protected or os.path.basename(rp) in protected_names:
            raise ValueError(f"{key} output {plan[key]} is a "
                             "protected phase-1/phase-2 path; refusing")
        if rp in seen:
            raise ValueError(f"{key} output {plan[key]} duplicates "
                             f"{seen[rp]} output; refusing")
        seen[rp] = key
    return plan


def plan_fresh(tag, weights=None, receipt=None, progress=None,
               npz=None, phase2_jsonl=None):
    """Pure path plan for a FRESH tagged run (random init,
    github-only arm). Same no-clobber rules as a continuation:
    outputs live in the tag namespace and can never resolve
    onto phase-1/phase-2 protected paths. No file writes."""
    if not tag or not _TAG_RE.match(tag):
        raise ValueError(f"fresh tag {tag!r}: [a-z0-9_-], <=41")
    plan = dict(
        source=None, tag=tag, fresh=True,
        phase2_jsonl=str(phase2_jsonl) if phase2_jsonl else None,
        progress=progress or f"checkpoints/{tag}_progress.pkl",
        weights=weights or f"weights_rust_{tag}.bin",
        receipt=receipt or f"rust_{tag}_receipt.json",
        npz=npz or f"checkpoints/rust_{tag}.npz")
    return _check_tagged_outputs(plan)


def resolve_progress_path(plan, phase2_jsonl):
    """Where training progress checkpoints go. A continuation
    always uses its tagged plan progress -- including the
    phase2_github arm, which must never fall back to the
    fresh phase-2 checkpoints/phase2_progress.pkl (or the
    phase-1 PROGRESS). A fresh-tag plan likewise uses its
    tagged progress. Untagged fresh phase-2 keeps
    phase2_progress; fresh local-only keeps None
    (-> PROGRESS in train_arm)."""
    if plan is not None:
        return plan["progress"]
    if phase2_jsonl:
        return "checkpoints/phase2_progress.pkl"
    return None


def check_continuation_outputs(plan, resume=False):
    """Existing outputs: fresh run refuses (never clobber a
    prior continuation); --resume may overwrite only its own
    tagged outputs, and only if its progress file exists to
    resume from (else it is a fresh run wearing resume)."""
    existing = [plan[k] for k in ("progress", "weights",
                                  "receipt", "npz")
                if os.path.exists(plan[k])]
    if existing and not resume:
        raise ValueError(
            f"tagged outputs already exist {existing}; "
            "refusing to clobber -- use --resume to continue "
            "that run or a new tag")
    if resume and existing and not os.path.exists(plan["progress"]):
        raise ValueError(
            f"--resume but no progress file {plan['progress']} "
            f"(existing {existing}); refusing to guess")
    return existing


def load_continuation(source):
    """Read-only load + validate a progress checkpoint as an
    R2 source. Returns deep-copied params (source arrays are
    never mutated), base_step, data RNG state, source sha256.
    Optimizer moments are returned too; train_arm decides
    carry vs reset (default reset, see --continue-optimizer)."""
    if not os.path.isfile(source):
        raise ValueError(f"continuation source not found: {source}")
    raw = open(source, "rb").read()
    saved = pickle.loads(raw)
    if not isinstance(saved, dict) or "p" not in saved \
            or "step" not in saved:
        raise ValueError(f"{source}: not a progress checkpoint "
                         "(needs p + step)")
    base_step = saved["step"]
    if not isinstance(base_step, int) or base_step <= 0:
        raise ValueError(f"{source}: bad base step {base_step!r}")
    shapes = {k: x.shape for k, x in
              init_params(CFG, np.random.default_rng(0)).items()}
    p = {}
    for k, shape in shapes.items():
        if k not in saved["p"]:
            raise ValueError(f"{source}: missing param {k}")
        arr = np.array(saved["p"][k], dtype=np.float32, copy=True)
        if arr.shape != shape:
            raise ValueError(f"{source}: param {k} shape "
                             f"{arr.shape} != {shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{source}: param {k} not finite")
        p[k] = arr
    extra = set(saved["p"]) - set(shapes)
    if extra:
        raise ValueError(f"{source}: unexpected params {sorted(extra)}")
    assert sum(x.size for x in p.values()) == TARGET
    moments = {}
    for name in ("m", "v"):
        if isinstance(saved.get(name), dict):
            moments[name] = {
                k: np.array(saved[name][k], dtype=np.float32,
                            copy=True)
                for k in shapes if k in saved[name]
                and np.shape(saved[name][k]) == shapes[k]}
    return dict(p=p, base_step=base_step,
                rng_state=saved.get("rng_state"),
                moments=moments, source=str(source),
                source_sha256=hashlib.sha256(raw).hexdigest(),
                source_bytes=len(raw))
TOKENIZER_SAMPLE_CHARS = 2_500_000


class FimBPE(BPE):
    """BPE (768) + 3 FIM specials at ids 768..770, chunk-cached encode."""

    def __init__(self, merges):
        super().__init__(merges)
        assert len(self.tokens) == BPE_VOCAB, len(self.tokens)
        self.tokens = self.tokens + FIM_SPECIALS
        self._chunk_cache = {}

    @property
    def vocab(self):
        return len(self.tokens)

    def encode(self, text):
        from bpe import CHUNK
        out = []
        for chunk in CHUNK.findall(sanitize(text)):
            ids = self._chunk_cache.get(chunk)
            if ids is None:
                ids = tuple(self.encode_chunk(chunk))
                self._chunk_cache[chunk] = ids
            out.extend(ids)
        return out


def tokenizer(manifest, texts, force=False):
    os.makedirs("tokenizer", exist_ok=True)
    path = "tokenizer/rust_bpe768.json"
    if os.path.exists(path) and not force:
        bpe = FimBPE([tuple(m) for m in json.load(open(path))["merges"]])
        print(f"tokenizer loaded {path} vocab {bpe.vocab}", flush=True)
        return bpe
    # stratified sample: per-repo cap proportional to target share,
    # deterministic file shuffle, whole files then a final slice
    rng = np.random.default_rng(SEED)
    shares = manifest["target_shares"]
    train_files = {}
    for e in manifest["files"]:
        if e["split"] == "train":
            train_files.setdefault(e["repo"], []).append(e)
    sample_parts = []
    for repo, files in train_files.items():
        cap = int(TOKENIZER_SAMPLE_CHARS * shares.get(repo, 0))
        if cap <= 0:
            continue
        order = rng.permutation(len(files))
        got = 0
        for idx in order:
            if got >= cap:
                break
            e = files[idx]
            text = open(os.path.join(manifest.get("workspace")
                                     or WORKSPACE, e["path"]),
                        encoding="utf-8",
                        errors="replace").read()
            take = text[:cap - got]
            sample_parts.append(take)
            got += len(take)
        print(f"tokenizer sample {repo}: {got} chars (cap {cap})",
              flush=True)
    sample = "\x00".join(sample_parts)
    print(f"training BPE on {len(sample)} sample chars", flush=True)
    base = train_bpe(sample, BPE_VOCAB)
    base.save(path)
    json.dump(dict(merges=base.merges, specials=FIM_SPECIALS),
              open("tokenizer/rust_bpe771_fim.json", "w"))
    return FimBPE(base.merges)


def encode_all(bpe, manifest, texts):
    """Per-repo/split token arrays, cached in encoded/ (gitignored)."""
    os.makedirs("encoded", exist_ok=True)
    key = hashlib.sha256(json.dumps(
        [manifest["unique_files"], manifest["total_chars"],
         bpe.merges]).encode()).hexdigest()[:12]
    meta_path = "encoded/meta.json"
    cached = {}
    if os.path.exists(meta_path):
        cached = json.load(open(meta_path))
    out = {}
    for repo, splits in texts.items():
        out[repo] = {}
        for split, text in splits.items():
            name = f"{repo}_{split}"
            npy = f"encoded/{name}.npy"
            if cached.get(name) == key and os.path.exists(npy):
                out[repo][split] = np.load(npy)
            else:
                t0 = time.time()
                arr = np.array(bpe.encode(text), dtype=np.int64)
                np.save(npy, arr)
                cached[name] = key
                out[repo][split] = arr
                print(f"encoded {name}: {len(arr)} tokens "
                      f"({len(text)} chars, {time.time()-t0:.0f}s)",
                      flush=True)
    json.dump(cached, open(meta_path, "w"))
    return out


def fim_sequence(span, rng):
    assert len(span) == FIM_SPAN
    mid_len = int(rng.integers(12, 44))
    pre_len = int(rng.integers(20, FIM_SPAN - mid_len - 20 + 1))
    return np.concatenate(
        [[PRE], span[:pre_len], [SUF], span[pre_len + mid_len:],
         [MID], span[pre_len:pre_len + mid_len],
         [DOC_SEP]]).astype(np.int64)


def make_batch(arrays, repos, probs, rng, batch, seq,
               row_mix="legacy", middle_weight=2.0, tokens=None):
    """Legacy (default): half L2R / half PSM, seq128, (idx, tgt),
    RNG order exactly as phase 1. cycle7 (round S, R prereg):
    L2R2/SPM5/PSM1 per 8, middle-only weights, (idx, tgt, w);
    seq 128 or 256; block-aligned iff tokens (BPE pieces) given.
    psm_control (round U): legacy kinds, cycle7 geometry,
    loss-everywhere weights -- the R2 matched control.
    Local-only path -- phase-2/Strandset uses MixedSampler."""
    if row_mix == "legacy":
        assert seq == FIM_SPAN + 3
        rows = []
        for i in range(batch):
            repo = repos[int(rng.choice(len(repos), p=probs))]
            arr = arrays[repo]["train"]
            if i < batch // 2:
                s = int(rng.random() * (len(arr) - seq - 1))
                rows.append(arr[s:s + seq + 1])
            else:
                for _try in range(20):
                    s = int(rng.random() * (len(arr) - FIM_SPAN - 1))
                    span = arr[s:s + FIM_SPAN]
                    if not (span == DOC_SEP).any():
                        break
                rows.append(fim_sequence(span, rng))
        rows = np.stack(rows)
        return rows[:, :-1], rows[:, 1:]
    if row_mix not in ("cycle7", "psm_control"):
        raise ValueError(f"row_mix {row_mix!r}")
    from phase2_sampler import fim_row_and_weights, row_kinds
    span_len = seq - 3
    rows, weights = [], []
    for kind in row_kinds(batch, row_mix):
        repo = repos[int(rng.choice(len(repos), p=probs))]
        arr = arrays[repo]["train"]
        if kind == "l2r":
            s = int(rng.integers(0, len(arr) - seq))
            rows.append(np.asarray(arr[s:s + seq + 1], dtype=np.int64))
            weights.append(np.ones(seq))
        else:
            span = None
            for _try in range(20):
                s = int(rng.integers(0, len(arr) - span_len))
                cand = np.asarray(arr[s:s + span_len], dtype=np.int64)
                if not (cand == DOC_SEP).any():
                    span = cand
                    break
            if span is None:
                span = cand  # phase-1 behaviour: last try wins
            row, w, _tier = fim_row_and_weights(
                span, rng, seq, (PRE, SUF, MID, DOC_SEP), fmt=kind,
                tokens=tokens, middle_weight=middle_weight)
            if row_mix == "psm_control":
                # matched control: same spans/geometry, legacy
                # half-L2R/half-PSM mix, loss everywhere
                w = np.ones(seq)
            rows.append(row); weights.append(w)
    rows = np.stack(rows)
    return rows[:, :-1], rows[:, 1:], np.stack(weights)


def train_arm(arrays, shares, steps, batch, seq, resume=False,
              lr_scale_mode="sqrt", log_every=25, ckpt_every=50,
              prefetch=2, batch_fn=None, progress_path=None,
              row_mix="legacy", middle_weight=2.0, tokens=None,
              init_state=None, continue_optimizer="reset"):
    # batch_fn(rng, batch, seq) -> (idx, tgt) or (idx, tgt, w)
    # overrides make_batch (phase-2 MixedSampler); progress_path
    # overrides the phase-1 checkpoint so a phase-2/dry run can
    # never clobber phase 1. row_mix="cycle7" (round S) is the
    # R-prereg mix + middle-only loss; default legacy unchanged.
    # init_state (round U, load_continuation): steps counts
    # ADDITIONAL steps; LR schedule + Adam bias correction run
    # on local step 1..steps (fresh WSD over the continuation
    # horizon -- the 12k schedule had decayed to its floor),
    # global step = base_step + local in logs/checkpoints.
    # Optimizer moments reset by default (new recipe/horizon;
    # stale Muon/Adam state would confound the arm), carry is
    # explicit. Data RNG state carries from the source when
    # present, so the data sequence continues, not repeats.
    # progress_path must already be a no-clobber plan path
    # (plan_continuation) -- enforced here too: a continuation
    # may never write the phase-1 progress file.
    progress_path = progress_path or PROGRESS
    if init_state is not None and _real(progress_path) in (
            _real(PROGRESS), _real("checkpoints/phase2_progress.pkl")):
        raise ValueError("continuation progress_path is a "
                         "protected phase-1/phase-2 checkpoint; "
                         "refusing (use the tagged plan progress)")
    if continue_optimizer not in ("reset", "carry"):
        raise ValueError(f"continue_optimizer {continue_optimizer!r}")
    if steps < 1:
        raise ValueError(f"steps {steps} < 1")
    validate_batch(batch, seq, row_mix=row_mix)
    lr_scale = lr_scale_for_batch(batch, mode=lr_scale_mode)
    print(f"row_mix {row_mix} middle_weight {middle_weight} "
          f"block_aligned {tokens is not None}", flush=True)
    print(f"batch {batch} seq {seq} lr_scale {lr_scale:.3f} "
          f"({lr_scale_mode}) log_every {log_every} "
          f"ckpt_every {ckpt_every} prefetch {prefetch}", flush=True)
    print("threads:", thread_env_guidance(), flush=True)
    repos = [r for r in shares if shares[r] > 0
             and len(arrays[r].get("train", [])) > seq + 1]
    probs = np.array([shares[r] for r in repos], dtype=np.float64)
    probs = probs / probs.sum()
    print("sampling repos", dict(zip(repos, np.round(probs, 4))),
          flush=True)
    base_step = int(init_state["base_step"]) if init_state else 0
    if init_state is not None:
        p = {k: np.array(x, dtype=np.float32, copy=True)
             for k, x in init_state["p"].items()}
        print(f"continuation from step {base_step} "
              f"(+{steps} steps, optimizer {continue_optimizer}, "
              f"source sha256 {init_state.get('source_sha256', '?')[:12]})",
              flush=True)
    else:
        rng_init = np.random.default_rng(SEED)
        p = {k: x.astype(np.float32)
             for k, x in init_params(CFG, rng_init).items()}
    params = sum(x.size for x in p.values())
    assert params == TARGET, (params, TARGET)
    rng_data = np.random.default_rng(SEED)
    if init_state is not None and init_state.get("rng_state"):
        rng_data.bit_generator.state = init_state["rng_state"]
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    if init_state is not None and continue_optimizer == "carry":
        for name, dst in (("m", m), ("v", v)):
            for k, x in init_state.get("moments", {}).get(
                    name, {}).items():
                if k in dst and x.shape == dst[k].shape:
                    dst[k] = np.array(x, dtype=np.float32, copy=True)
    losses, start_step = [], 0
    if resume and os.path.exists(progress_path):
        saved = pickle.load(open(progress_path, "rb"))
        if init_state is not None:
            if int(saved.get("base_step", -1)) != base_step:
                raise ValueError(
                    f"resume progress base_step "
                    f"{saved.get('base_step')} != source base_step "
                    f"{base_step}; refusing (wrong tag/source?)")
            start_step = int(saved.get("local_step", 0))
            if not 0 < start_step <= steps:
                raise ValueError(
                    f"resume local_step {start_step} not in "
                    f"(0, {steps}]; wrong --steps?")
            # local_step == steps: training finished but the
            # process died before eval/receipt; loop is empty
            # and main regenerates weights/receipt from p.
        else:
            start_step = int(saved["step"])
            if not 0 < start_step <= steps:
                raise ValueError(
                    f"resume step {start_step} not in "
                    f"(0, {steps}]; wrong --steps?")
        p, m, v = saved["p"], saved["m"], saved["v"]
        losses = saved["losses"]
        rng_data.bit_generator.state = saved["rng_state"]
        print(f"resumed at local step {start_step} "
              f"(global {base_step + start_step})", flush=True)
    t0 = time.time()
    if batch_fn is not None:
        make = lambda: batch_fn(rng_data, batch, seq)
    else:
        make = lambda: make_batch(arrays, repos, probs, rng_data,
                                  batch, seq, row_mix=row_mix,
                                  middle_weight=middle_weight,
                                  tokens=tokens)
    prefetcher = BatchPrefetcher(make, depth=prefetch)
    for step in range(start_step + 1, steps + 1):
        batch_out = prefetcher.next()
        idx, tgt = batch_out[0], batch_out[1]
        loss_w = batch_out[2] if len(batch_out) > 2 else None
        if row_mix in ("cycle7", "psm_control") and loss_w is None:
            raise ValueError(f"{row_mix} batch without loss_weights")
        loss, cache = forward(p, CFG, idx, tgt, loss_weights=loss_w)
        g = backward(p, CFG, idx, tgt, cache, loss_weights=loss_w)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = wsd_lr(step, steps, LR_BASE * lr_scale)
        mlr = MUON_LR * lr_scale * (lr / (LR_BASE * lr_scale))
        for k in p:
            if is_hidden(k):
                m[k] = 0.95 * m[k] + g[k].astype(np.float32)
                upd = newton_schulz(g[k] + 0.95 * m[k])
                scale = max(1.0, p[k].shape[0] / p[k].shape[1]) ** 0.5
                p[k] -= mlr * scale * upd
                p[k] -= (mlr * WD * p[k]).astype(np.float32)
            else:
                gg = g[k].astype(np.float32)
                m[k] = 0.9 * m[k] + 0.1 * gg
                v[k] = 0.95 * v[k] + 0.05 * gg * gg
                mh = m[k] / (1 - 0.9 ** step)
                vh = v[k] / (1 - 0.95 ** step)
                p[k] -= (lr * mh / (np.sqrt(vh) + 1e-8)).astype(np.float32)
                if p[k].ndim == 2:
                    p[k] -= (lr * WD * p[k]).astype(np.float32)
        losses.append(float(loss))
        if step % log_every == 0 or step == steps:
            elapsed = time.time() - t0
            done = step - start_step
            eta = elapsed / max(done, 1) * (steps - step)
            print(f"rust phase1 step {base_step + step}/"
                  f"{base_step + steps} (local {step}/{steps}) "
                  f"loss {np.mean(losses[-log_every:]):.3f} "
                  f"elapsed {elapsed:.0f}s eta {eta:.0f}s", flush=True)
        if step % ckpt_every == 0 or step == steps:
            parent = os.path.dirname(progress_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            with open(progress_path + ".tmp", "wb") as f:
                pickle.dump(dict(
                    p=p, m=m, v=v, losses=losses,
                    step=base_step + step, base_step=base_step,
                    local_step=step, row_mix=row_mix,
                    rng_state=rng_data.bit_generator.state), f)
            os.replace(progress_path + ".tmp", progress_path)
    prefetcher.close()
    return p, losses, time.time() - t0, dict(zip(repos, probs.tolist()))


def eval_bpc(p32, bpe, toks, cap=30000):
    """Bits/char, non-overlapping ctx windows, float32, capped tokens."""
    toks = toks[:cap]
    T = CFG["ctx"]
    tot_nll, tot_tok, tot_chars = 0.0, 0, 0
    tok_lens = np.array([len(t) for t in bpe.tokens])
    for s in range(0, len(toks) - T - 1, T):
        idx = toks[s:s + T][None]
        tgt = toks[s + 1:s + T + 1][None]
        loss, _ = forward(p32, CFG, idx, tgt)
        tot_nll += float(loss) * T
        tot_tok += T
        tot_chars += int(tok_lens[tgt[0]].sum())
    if tot_tok == 0:
        return None
    return dict(bits_per_char=round(tot_nll / np.log(2) / tot_chars, 4),
                nll_per_token=round(tot_nll / tot_tok, 4),
                eval_tokens=tot_tok, eval_chars=tot_chars)


def greedy(p32, prompt_ids, max_new, stop_ids):
    ids, out = list(prompt_ids), []
    for _ in range(max_new):
        logits = forward(p32, CFG,
                         np.array([ids[-CFG["ctx"]:]]))[0][0, -1]
        nxt = int(np.argmax(logits))
        if nxt in stop_ids:
            break
        ids.append(nxt)
        out.append(nxt)
    return out


def fim_eval(p32, bpe, arrays):
    """Teacher-forced middle NLL FIM vs L2R on held+probe spans."""
    stats = {k: [0.0, 0, 0] for k in ("fim", "l2r")}
    greedy_rows = []
    spans = []
    for repo, splits in arrays.items():
        for split in ("held", "probe"):
            arr = splits.get(split)
            if arr is None or len(arr) < 200:
                continue
            for s in range(0, len(arr) - 114, 5000):
                span = arr[s:s + 114]
                if not (span == DOC_SEP).any():
                    spans.append((repo, span))
    for repo, span in spans[:80]:
        prefix, middle, suffix = span[:50], span[50:74], span[74:114]
        seq = np.concatenate([[PRE], prefix, [SUF], suffix, [MID],
                              middle, [DOC_SEP]])
        logits = forward(p32, CFG, seq[None])[0][0]
        start = 1 + 50 + 1 + 40 + 1
        for j, tok in enumerate(middle):
            lg = logits[start + j - 1].astype(np.float64)
            lg = lg - lg.max()
            prob = np.exp(lg) / np.exp(lg).sum()
            st = stats["fim"]
            st[0] += -np.log(max(prob[tok], 1e-12)); st[1] += 1
            st[2] += int(np.argmax(lg) == tok)
        seq = np.concatenate([prefix, middle])
        logits = forward(p32, CFG, seq[None])[0][0]
        for j, tok in enumerate(middle):
            lg = logits[50 + j - 1].astype(np.float64)
            lg = lg - lg.max()
            prob = np.exp(lg) / np.exp(lg).sum()
            st = stats["l2r"]
            st[0] += -np.log(max(prob[tok], 1e-12)); st[1] += 1
            st[2] += int(np.argmax(lg) == tok)
        if len(greedy_rows) < 12:
            prompt = np.concatenate([[PRE], prefix, [SUF], suffix, [MID]])
            gen = greedy(p32, prompt.tolist(), 32,
                         {DOC_SEP, PRE, SUF, MID})
            gen_text, mid_text = bpe.decode(gen), bpe.decode(middle.tolist())
            greedy_rows.append(dict(
                repo=repo, middle=mid_text[:120],
                fim_text=gen_text[:120],
                exact=gen_text == mid_text,
                edit_sim=round(difflib.SequenceMatcher(
                    None, gen_text, mid_text).ratio(), 4)))
    out = dict(spans=min(len(spans), 80), teacher_forced={})
    for k, (nll, n, correct) in stats.items():
        out["teacher_forced"][k] = dict(
            middle_nll_per_token=round(nll / n, 4), n_tokens=n,
            argmax_accuracy=round(correct / n, 4))
    out["greedy_fim"] = dict(
        n=len(greedy_rows),
        exact=sum(r["exact"] for r in greedy_rows),
        mean_edit_sim=round(float(np.mean(
            [r["edit_sim"] for r in greedy_rows])), 4))
    out["greedy_samples"] = greedy_rows[:4]
    print("fim_eval", json.dumps(
        {k: v for k, v in out.items() if k != "greedy_samples"}),
        flush=True)
    return out


PROMPTS = [
    "fn main() {\n    let xs = vec![1, 2, 3];\n    ",
    "impl Point {\n    fn new(x: i64, y: i64) -> Self {\n        ",
    "fn count_even(xs: &[i64]) -> usize {\n    let mut n = 0;\n    ",
    "match result {\n        Ok(value) => ",
]


def sample_completions(p32, bpe):
    out = []
    for prompt in PROMPTS:
        gen = greedy(p32, bpe.encode(prompt), 48,
                     {DOC_SEP, PRE, SUF, MID})
        out.append(dict(prompt=prompt,
                        greedy_completion=bpe.decode(gen)))
        print(f"--- prompt {prompt!r}\n{bpe.decode(gen)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--lr-scale", default="sqrt",
                    choices=["sqrt", "linear", "none"],
                    help="LR scaling vs tuned batch 8 (sqrt default)")
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--ckpt-every", type=int, default=50)
    ap.add_argument("--prefetch", type=int, default=2,
                    help="batch prefetch depth, 0=inline")
    ap.add_argument("--workspace", default=None,
                    help="folder containing the canonical repos "
                         "(AIO: /media/infektedpc/1TB/Workspace)")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--phase2-jsonl", default=None,
                    help="phase-2 JSONL docs (phase2_strandset.py / "
                         "phase2_github.py); enables the 30/70 mixed "
                         "sampler. With --continue-from this is the "
                         "tagged phase2_github continuation arm; "
                         "WITHOUT it, this is a FRESH run that "
                         "overwrites the phase-1 weights/receipt/npz")
    ap.add_argument("--row-mix", default="legacy",
                    choices=["legacy", "cycle7", "psm_control"],
                    help="legacy half L2R/PSM (default), cycle7 "
                         "L2R2/SPM5/PSM1 + middle-only loss "
                         "(R prereg, round S), or psm_control "
                         "matched R2 control (round U)")
    ap.add_argument("--middle-weight", type=float, default=2.0,
                    help="cycle7 FIM middle+doc-sep loss weight")
    ap.add_argument("--local-share", type=float, default=0.3,
                    help="local fraction of rows with --phase2-jsonl")
    ap.add_argument("--receipt", default=None,
                    help="default rust_phase1_receipt.json; "
                         "continuation derives from --continue-tag")
    ap.add_argument("--weights", default=None,
                    help="default weights_rust_phase1.bin; "
                         "continuation derives from --continue-tag")
    ap.add_argument("--continue-from", default=None, metavar="PKL",
                    help="continuation: read-only source progress "
                         "checkpoint (e.g. checkpoints/"
                         "rust_phase1_progress.pkl). --steps then "
                         "counts ADDITIONAL steps. Outputs go to a "
                         "tagged namespace and can never clobber "
                         "the source/phase-1. Combine with "
                         "--phase2-jsonl for the phase2_github arm "
                         "(legacy row-mix allowed there).")
    ap.add_argument("--continue-tag", default=None,
                    help="output namespace tag (default "
                         "r2_cycle7 / r2_psm_control / "
                         "phase2_github with --phase2-jsonl)")
    ap.add_argument("--continue-optimizer", default="reset",
                    choices=["reset", "carry"],
                    help="reset (default): fresh Muon/Adam + "
                         "fresh WSD over continuation horizon; "
                         "carry: keep source moments")
    ap.add_argument("--progress", default=None,
                    help="tagged progress path override "
                         "(still no-clobber checked)")
    ap.add_argument("--npz", default=None,
                    help="tagged npz path override "
                         "(still no-clobber checked)")
    ap.add_argument("--fresh-tag", default=None,
                    help="FRESH random-init tagged arm (github-"
                         "only): requires --phase2-jsonl and "
                         "--local-share 0; outputs go to the tag "
                         "namespace (weights_rust_<tag>.bin, "
                         "rust_<tag>_receipt.json, checkpoints/"
                         "<tag>_progress.pkl, checkpoints/"
                         "rust_<tag>.npz) and can never clobber "
                         "phase-1/24k or phase2_github outputs; "
                         "existing tagged outputs refuse unless "
                         "--resume. Mutually exclusive with "
                         "--continue-from")
    ap.add_argument("--dry-run", action="store_true",
                    help="validate source/tagged output plan, "
                         "print it, write nothing, train nothing "
                         "(needs --continue-from or --fresh-tag)")
    args = ap.parse_args()
    plan = fresh_plan = init_state = None
    if args.dry_run and not (args.continue_from or args.fresh_tag):
        ap.error("--dry-run needs --continue-from or --fresh-tag")
    if args.fresh_tag and args.continue_from:
        ap.error("--fresh-tag and --continue-from are mutually "
                 "exclusive (fresh random init vs continuation)")
    if args.continue_from:
        if args.phase2_jsonl and not (
                os.path.isfile(args.phase2_jsonl)
                and os.path.getsize(args.phase2_jsonl) > 0):
            ap.error(f"--phase2-jsonl {args.phase2_jsonl} missing "
                     "or empty; build it first (phase2_github.py / "
                     "phase2_github_aio.sh) -- it is gitignored, "
                     "a pull does not bring it")
        try:
            plan = plan_continuation(
                args.continue_from, tag=args.continue_tag,
                row_mix=args.row_mix, weights=args.weights,
                receipt=args.receipt, progress=args.progress,
                npz=args.npz, phase2_jsonl=args.phase2_jsonl)
            check_continuation_outputs(plan, resume=args.resume)
            init_state = load_continuation(args.continue_from)
        except ValueError as e:
            ap.error(str(e))
        print("continuation plan", json.dumps(
            dict(plan, base_step=init_state["base_step"],
                 additional_steps=args.steps,
                 local_share=(args.local_share
                              if args.phase2_jsonl else None),
                 optimizer=args.continue_optimizer,
                 source_sha256=init_state["source_sha256"]),
            indent=1), flush=True)
        if args.dry_run:
            print("dry-run: source valid, outputs clear, "
                  "nothing written, nothing trained")
            return
        args.weights, args.receipt = plan["weights"], plan["receipt"]
    elif args.fresh_tag:
        if not args.phase2_jsonl:
            ap.error("--fresh-tag is the github-only arm; it "
                     "needs --phase2-jsonl")
        if args.local_share != 0:
            ap.error("--fresh-tag github-only arm requires "
                     f"--local-share 0 (got {args.local_share}); "
                     "local rows would train on Joel's repos")
        if not (os.path.isfile(args.phase2_jsonl)
                and os.path.getsize(args.phase2_jsonl) > 0):
            ap.error(f"--phase2-jsonl {args.phase2_jsonl} missing "
                     "or empty; build it first "
                     "(github_only_nocomments_aio.sh) -- it is "
                     "gitignored, a pull does not bring it")
        if args.row_mix == "psm_control":
            ap.error("--row-mix psm_control is the R2 control; "
                     "it needs --continue-from")
        try:
            fresh_plan = plan_fresh(
                args.fresh_tag, weights=args.weights,
                receipt=args.receipt, progress=args.progress,
                npz=args.npz, phase2_jsonl=args.phase2_jsonl)
            check_continuation_outputs(fresh_plan,
                                       resume=args.resume)
        except ValueError as e:
            ap.error(str(e))
        print("fresh plan", json.dumps(
            dict(fresh_plan, steps=args.steps, batch=args.batch,
                 seq=args.seq, local_share=args.local_share,
                 positions=args.steps * args.batch * args.seq),
            indent=1), flush=True)
        if args.dry_run:
            print("dry-run: fresh tagged outputs clear, "
                  "nothing written, nothing trained")
            return
        args.weights, args.receipt = (fresh_plan["weights"],
                                      fresh_plan["receipt"])
    else:
        if args.row_mix == "psm_control":
            ap.error("--row-mix psm_control is the R2 control; "
                     "it needs --continue-from")
        if args.row_mix == "cycle7" and args.resume:
            ap.error("--row-mix cycle7 --resume without "
                     "--continue-from refused: that would resume "
                     "into phase-1 progress with a new recipe")
        args.weights = args.weights or "weights_rust_phase1.bin"
        args.receipt = args.receipt or "rust_phase1_receipt.json"
        if args.phase2_jsonl:
            print("WARNING: --phase2-jsonl WITHOUT --continue-from "
                  "is a FRESH run from random init; at the end it "
                  f"OVERWRITES {args.weights}, {args.receipt} and "
                  "checkpoints/rust_phase1.npz (progress: "
                  "checkpoints/phase2_progress.pkl). To continue "
                  "the trained model instead, add --continue-from "
                  "checkpoints/rust_phase1_progress.pkl (tagged "
                  "phase2_github outputs, nothing clobbered).",
                  flush=True)
    t_start = time.time()
    manifest = build_manifest(workspace=args.workspace)
    print(f"manifest {manifest['unique_files']} files "
          f"{manifest['total_chars']} chars shares "
          f"{manifest['target_shares']}", flush=True)
    texts = load_texts(manifest)
    bpe = tokenizer(manifest, texts)
    arrays = encode_all(bpe, manifest, texts)
    train_tokens = {r: int(len(s["train"])) for r, s in arrays.items()
                    if "train" in s}
    unique_train = sum(train_tokens.values())
    held_chars = sum(s["held_chars"]
                     for s in manifest["summary"].values())
    held_tokens = sum(len(s["held"]) for s in arrays.values()
                      if "held" in s)
    print(f"unique train tokens {unique_train} held chars/token "
          f"{held_chars / max(held_tokens,1):.3f}", flush=True)
    if args.data_only:
        return
    sampler = None
    strand = None
    batch_fn = None
    progress_path = resolve_progress_path(plan or fresh_plan,
                                          args.phase2_jsonl)
    if args.phase2_jsonl:
        from phase2_sampler import MixedSampler, load_strandset_jsonl
        strand = load_strandset_jsonl(args.phase2_jsonl, bpe.encode)
        sampler = MixedSampler(arrays, manifest["target_shares"],
                               strand, local_share=args.local_share,
                               row_mix=args.row_mix,
                               middle_weight=args.middle_weight,
                               tokens=bpe.tokens)
        batch_fn = sampler.make_batch
        print("phase2 sampler", sampler.stats(), flush=True)
        print(f"progress checkpoint: {progress_path}", flush=True)
    p, losses, secs, sampling = train_arm(
        arrays, manifest["target_shares"], args.steps, args.batch,
        args.seq, resume=args.resume, lr_scale_mode=args.lr_scale,
        log_every=args.log_every, ckpt_every=args.ckpt_every,
        prefetch=args.prefetch, batch_fn=batch_fn,
        progress_path=progress_path, row_mix=args.row_mix,
        middle_weight=args.middle_weight, tokens=bpe.tokens,
        init_state=init_state,
        continue_optimizer=args.continue_optimizer)
    if sampler is not None:
        print("phase2 sampler final", sampler.stats(), flush=True)
    p32 = {k: x.astype(np.float32) for k, x in p.items()}
    evals = {}
    for repo, splits in arrays.items():
        for split in ("held", "probe"):
            if split in splits and len(splits[split]) > CFG["ctx"] + 1:
                ev = eval_bpc(p32, bpe, splits[split])
                if ev:
                    evals[f"{repo}_{split}"] = ev
                    print(f"eval {repo}_{split}", ev, flush=True)
    # Round E: Strandset held bpc reported separately, NEVER in
    # evals/overall_held (different corpus; phase-1 held stays
    # comparable across runs with and without --phase2-jsonl).
    strand_held = None
    if strand is not None:
        from phase2_eval import eval_strand_held
        strand_held = eval_strand_held(p32, bpe, strand, CFG,
                                       forward)
        print("eval strandset_held", strand_held, flush=True)
    held_evs = [v for k, v in evals.items() if k.endswith("_held")]
    overall_held = dict(
        bits_per_char=round(
            sum(v["bits_per_char"] * v["eval_chars"] for v in held_evs)
            / sum(v["eval_chars"] for v in held_evs), 4),
        eval_chars=sum(v["eval_chars"] for v in held_evs))
    fim = fim_eval(p32, bpe, arrays)
    samples = sample_completions(p32, bpe)
    tagged = plan or fresh_plan
    npz_path = tagged["npz"] if tagged else "checkpoints/rust_phase1.npz"
    parent = os.path.dirname(npz_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    np.savez(npz_path, **{("p:" + k): x for k, x in p.items()})
    export2({k: x.astype(np.float64) for k, x in p.items()}, CFG, bpe,
            args.weights)
    p_back, cfg_back, _ = load2(args.weights)
    params_back = sum(x.size for x in p_back.values())
    assert params_back == TARGET and cfg_back == CFG
    positions = args.steps * args.batch * args.seq
    receipt = dict(
        phase=2 if sampler is not None else 1,
        local_only=sampler is None,
        phase2_jsonl=args.phase2_jsonl,
        local_share=args.local_share if sampler is not None else None,
        question="1M tied/RoPE + Rust BPE + FIM proof on local Rust, "
                 "Pluto capped 30%, RustV probe held out?",
        seed=SEED, params=TARGET, cfg=CFG,
        phase2_sampler=sampler.stats() if sampler else None,
        strandset_held_eval=strand_held,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd; "
               + ("batch half L2R / half PSM FIM (cycle-6 machinery)"
                  if args.row_mix == "legacy" else
                  "psm_control half L2R / half PSM, cycle7 span "
                  "geometry, loss everywhere (R2 matched control)"
                  if args.row_mix == "psm_control" else
                  "cycle7 L2R2/SPM5/PSM1 per 8, middle-only loss "
                  f"x{args.middle_weight}, block-aligned spans"),
        row_mix=args.row_mix, middle_weight=args.middle_weight,
        continuation=(dict(
            source=plan["source"], tag=plan["tag"],
            base_step=init_state["base_step"],
            additional_steps=args.steps,
            global_step=init_state["base_step"] + args.steps,
            optimizer=args.continue_optimizer,
            phase2_jsonl=plan["phase2_jsonl"],
            local_share=(args.local_share
                         if plan["phase2_jsonl"] else None),
            source_sha256=init_state["source_sha256"],
            progress=plan["progress"], npz=plan["npz"])
            if plan else None),
        fresh=(dict(tag=fresh_plan["tag"], random_init=True,
                    phase2_jsonl=fresh_plan["phase2_jsonl"],
                    local_share=args.local_share,
                    progress=fresh_plan["progress"],
                    npz=fresh_plan["npz"])
               if fresh_plan else None),
        steps=args.steps, batch=args.batch, seq=args.seq,
        token_positions=positions,
        corpus=dict(unique_files=manifest["unique_files"],
                    total_chars=manifest["total_chars"],
                    duplicates_dropped=len(
                        manifest["duplicates_dropped"]),
                    summary=manifest["summary"],
                    target_shares=manifest["target_shares"],
                    sampling_shares={k: round(v, 4)
                                     for k, v in sampling.items()},
                    train_tokens_by_repo=train_tokens,
                    unique_train_tokens=unique_train,
                    est_epochs=round(positions / unique_train, 4),
                    held_chars_per_token=round(
                        held_chars / max(held_tokens, 1), 3)),
        tokenizer=dict(file="tokenizer/rust_bpe771_fim.json",
                       vocab=bpe.vocab, specials=FIM_SPECIALS,
                       sample_chars=TOKENIZER_SAMPLE_CHARS,
                       note="768 merges on stratified train sample + "
                            "3 FIM specials; ASCII base alphabet, "
                            "non-ASCII sanitizes to space"),
        loss_first10=round(float(np.mean(losses[:10])), 4),
        loss_last10=round(float(np.mean(losses[-10:])), 4),
        train_seconds=round(secs, 1),
        eval_bits_per_char=evals,
        overall_held=overall_held,
        fim=fim, sample_completions=samples,
        weights=args.weights,
        weights_bytes=os.path.getsize(args.weights),
        weights_sha256=hashlib.sha256(
            open(args.weights, "rb").read()).hexdigest(),
        weights_load_verified_params=params_back,
        command=(f"python3 train_rust.py --steps {args.steps} "
                 f"--batch {args.batch} --seq {args.seq}"
                 + (f" --phase2-jsonl {args.phase2_jsonl} "
                    f"--local-share {args.local_share}"
                    if args.phase2_jsonl else "")
                 + (f" --row-mix {args.row_mix} --continue-from "
                    f"{plan['source']} --continue-tag {plan['tag']}"
                    if plan else "")
                 + (f" --fresh-tag {fresh_plan['tag']}"
                    if fresh_plan else "")
                 + (f" --workspace {args.workspace}"
                    if args.workspace else "")),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    label = (plan or fresh_plan or {}).get("tag", "phase1")
    print(f"VERDICT {label} done: local held bpc "
          f"{overall_held['bits_per_char']}, rustv probe "
          f"{evals.get('rustv_probe', {}).get('bits_per_char')}, "
          f"FIM middle NLL "
          f"{fim['teacher_forced']['fim']['middle_nll_per_token']} vs "
          f"L2R {fim['teacher_forced']['l2r']['middle_nll_per_token']}, "
          f"positions {positions} = {receipt['corpus']['est_epochs']} "
          f"epoch of {unique_train} unique train tokens"
          + (f", github held bpc "
             f"{strand_held['bits_per_char']}"
             if strand_held else ""))


if __name__ == "__main__":
    main()
