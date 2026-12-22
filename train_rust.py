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
import argparse, difflib, hashlib, json, os, pickle, time

import numpy as np

from bpe import BASE, BPE, sanitize, train_bpe
from corpus import WORKSPACE, build_manifest, load_texts
from model2 import backward, export2, forward, init_params, load2
from optim import is_hidden, newton_schulz, wsd_lr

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


def make_batch(arrays, repos, probs, rng, batch, seq):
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


def train_arm(arrays, shares, steps, batch, seq, resume=False):
    repos = [r for r in shares if shares[r] > 0
             and len(arrays[r].get("train", [])) > seq + 1]
    probs = np.array([shares[r] for r in repos], dtype=np.float64)
    probs = probs / probs.sum()
    print("sampling repos", dict(zip(repos, np.round(probs, 4))),
          flush=True)
    rng_init = np.random.default_rng(SEED)
    p = {k: x.astype(np.float32)
         for k, x in init_params(CFG, rng_init).items()}
    params = sum(x.size for x in p.values())
    assert params == TARGET, (params, TARGET)
    rng_data = np.random.default_rng(SEED)
    m = {k: np.zeros_like(x) for k, x in p.items()}
    v = {k: np.zeros_like(x) for k, x in p.items()}
    losses, start_step = [], 0
    if resume and os.path.exists(PROGRESS):
        saved = pickle.load(open(PROGRESS, "rb"))
        p, m, v = saved["p"], saved["m"], saved["v"]
        losses, start_step = saved["losses"], saved["step"]
        rng_data.bit_generator.state = saved["rng_state"]
        print(f"resumed at step {start_step}", flush=True)
    t0 = time.time()
    for step in range(start_step + 1, steps + 1):
        idx, tgt = make_batch(arrays, repos, probs, rng_data, batch, seq)
        loss, cache = forward(p, CFG, idx, tgt)
        g = backward(p, CFG, idx, tgt, cache)
        norm = np.sqrt(sum(float((x * x).sum()) for x in g.values()))
        if norm > 1.0:
            for k in g:
                g[k] = g[k] / norm
        lr = wsd_lr(step, steps, LR_BASE)
        mlr = MUON_LR * (lr / LR_BASE)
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
        if step % 25 == 0 or step == steps:
            elapsed = time.time() - t0
            done = step - start_step
            eta = elapsed / max(done, 1) * (steps - step)
            print(f"rust phase1 step {step}/{steps} "
                  f"loss {np.mean(losses[-25:]):.3f} "
                  f"elapsed {elapsed:.0f}s eta {eta:.0f}s", flush=True)
        if step % 50 == 0 or step == steps:
            os.makedirs("checkpoints", exist_ok=True)
            with open(PROGRESS + ".tmp", "wb") as f:
                pickle.dump(dict(p=p, m=m, v=v, losses=losses, step=step,
                                 rng_state=rng_data.bit_generator.state), f)
            os.replace(PROGRESS + ".tmp", PROGRESS)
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
    ap.add_argument("--workspace", default=None,
                    help="folder containing the canonical repos "
                         "(AIO: /media/infektedpc/1TB/Workspace)")
    ap.add_argument("--data-only", action="store_true")
    ap.add_argument("--receipt", default="rust_phase1_receipt.json")
    ap.add_argument("--weights", default="weights_rust_phase1.bin")
    args = ap.parse_args()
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
    p, losses, secs, sampling = train_arm(
        arrays, manifest["target_shares"], args.steps, args.batch,
        args.seq, resume=args.resume)
    p32 = {k: x.astype(np.float32) for k, x in p.items()}
    evals = {}
    for repo, splits in arrays.items():
        for split in ("held", "probe"):
            if split in splits and len(splits[split]) > CFG["ctx"] + 1:
                ev = eval_bpc(p32, bpe, splits[split])
                if ev:
                    evals[f"{repo}_{split}"] = ev
                    print(f"eval {repo}_{split}", ev, flush=True)
    held_evs = [v for k, v in evals.items() if k.endswith("_held")]
    overall_held = dict(
        bits_per_char=round(
            sum(v["bits_per_char"] * v["eval_chars"] for v in held_evs)
            / sum(v["eval_chars"] for v in held_evs), 4),
        eval_chars=sum(v["eval_chars"] for v in held_evs))
    fim = fim_eval(p32, bpe, arrays)
    samples = sample_completions(p32, bpe)
    os.makedirs("checkpoints", exist_ok=True)
    np.savez("checkpoints/rust_phase1.npz",
             **{("p:" + k): x for k, x in p.items()})
    export2({k: x.astype(np.float64) for k, x in p.items()}, CFG, bpe,
            args.weights)
    p_back, cfg_back, _ = load2(args.weights)
    params_back = sum(x.size for x in p_back.values())
    assert params_back == TARGET and cfg_back == CFG
    positions = args.steps * args.batch * args.seq
    receipt = dict(
        phase=1, local_only=True,
        question="1M tied/RoPE + Rust BPE + FIM proof on local Rust, "
                 "Pluto capped 30%, RustV probe held out?",
        seed=SEED, params=TARGET, cfg=CFG,
        recipe="muon-hidden lr0.02 + adamw beta2=0.95 wd=0.1 + wsd; "
               "batch half L2R / half PSM FIM (cycle-6 machinery)",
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
                 f"--batch {args.batch} --seq {args.seq}"),
        total_seconds=round(time.time() - t_start, 1),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(f"VERDICT phase1 proof done: held bpc "
          f"{overall_held['bits_per_char']}, rustv probe "
          f"{evals.get('rustv_probe', {}).get('bits_per_char')}, "
          f"FIM middle NLL "
          f"{fim['teacher_forced']['fim']['middle_nll_per_token']} vs "
          f"L2R {fim['teacher_forced']['l2r']['middle_nll_per_token']}, "
          f"positions {positions} = {receipt['corpus']['est_epochs']} "
          f"epoch of {unique_train} unique train tokens")


if __name__ == "__main__":
    main()
