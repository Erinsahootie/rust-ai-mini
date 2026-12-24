# rust-ai-mini — tiny Rust autocomplete model (phase 1, local-only)

Clone of tok-ai-mini for Rust: 1,024,000-param transformer
(vocab771 = 768 Rust BPE merges + 3 FIM specials, L2 d224 heads7
mlp496, tied embeddings + RoPE), inference-shape compatible with
tok-ai-mini's TOKGPT02 export, training Python/numpy
(Muon + AdamW + WSD, half of each batch PSM fill-in-the-middle).
Repo `Erinsahootie/rust-ai-mini` created by Erin 2026-12-22
(public, main); nothing pushed yet -- ready to push on her word.
Weights gitignored.

## Corpus (phase 1)

Canonical local Rust read in place, never copied
(`corpus_manifest.json` records repo/path/SHA-256/split per file):
**665 unique .rs files, 26,558,893 chars** after exact-hash dedup
(1 duplicate dropped), reproducing
`~/workspace/rust-ai-mini-scope/REPORT.md`. Duplicate worktrees
(pluto-dock/reconcile/paint-fix/newtab/libm-shim, risky-display-fix,
scratch) are never scanned. Excluded dirs: target/.git/
node_modules/vendor/build/dist/third-party/extern/deps.

- Pluto is 55% of chars; sampling share capped at **30%**
  (rustos 30.7%, RustyIDE 22.3%, risky 16.5%, tok-ui/pluto-android
  <0.3% each).
- Held-out by file, stratified by repo (~5% of files, deterministic
  path hash; tiny repos train-only). **RustV is a whole-repo probe**:
  all 57 files held out of phase-1 training.
- Tokenizer: BPE trained on a 2.5M-char stratified sample of train
  files; held-out fertility 2.224 chars/token; unique train tokens
  10,852,181 (the scope estimate of ~7.85M assumed 3.38
  chars/token — a 768-vocab BPE is less fertile than that).
  ASCII base alphabet: non-ASCII sanitizes to space, tabs to two
  spaces (lossy, documented).
- Phase-1 budget: 600 steps x batch 8 x seq 128 = 614,400 token
  positions ≈ **0.057 epoch** of unique train tokens. A pipeline
  proof, not a converged model.

## Run

```bash
python3 corpus.py                    # rebuild manifest, print counts
python3 train_rust.py --data-only    # tokenizer + encode cache
python3 train_rust.py --steps 600 --batch 8 --seq 128 [--resume]
python3 -m pytest tests/             # or run test fns directly
```

Writes `rust_phase1_receipt.json` (held-out bits/char per repo +
RustV probe, FIM metric, sample completions) and
`weights_rust_phase1.bin` (gitignored, load-verified 1,024,000).

## Phase-2 dataset ranking (checked 2026-12-22, not used in phase 1)

For a from-scratch 1M/10M autocomplete (not 14B SFT):

1. **Strandset-Rust-v1** — best phase-2 candidate: 191,008
   synthetic examples, Apache-2.0, claimed 94.3% compile, 15
   categories incl. FIM. Extract code/FIM only, sample a subset,
   re-verify compile + dedup ourselves before training.
2. **The Stack v2** — phase-2 breadth, but gated terms (Erin owes
   terms acceptance + token via Secure Vault), SWHIDs not content,
   bulk Software Heritage/INRIA agreement, per-file licenses.
3. **gaianet/learn-rust** — RAG book/QA vectors; low priority,
   docs mix only.
4. **Magicoder-Rust-cleaned-3.9K + Neloy instruction** — small SFT
   sets, unverified, low priority.
5. **microsoft/Verus** — formal-proof niche, license unclear /
   noncommercial-research risk: skip.
6. **introspector/rust** (HF) — "Complete Rust Compilation Pipeline
   Dataset": semantic/cargo/LLVM-IR analysis in Parquet, multi-GB,
   but source is a single project (llvm-sys.rs), licenses follow
   source projects, extraction tools AGPL-3.0. Not a broad Rust
   source corpus; possible later auxiliary semantic/IR data only.
   Not downloaded/trained in phase 1.
7. **docs.rs `corpora` crate** — documentation-corpus validator,
   not a training dataset. No action.

Phase 2 shape (Erin's call): local 25–35% (target style) + public
permissive 65–75% to ~20M tokens for the 1M rung; 10,240k rung
wants ~100–200M tokens and overnight box training. IDE integration
(RustyIDE autocomplete via cache/copy/rerank) only after eval.

## AIO training (Erin's box)

See `AIO.md`: Erin says push, Hootie
pushes, she clones into `/media/infektedpc/1TB/Workspace/`,
`chmod +x run_aio.sh`, `./run_aio.sh` (check), `./run_aio.sh train`
(3,000 steps ≈ 0.28 epoch, checkpoint/resume every 50 steps,
COMPLETED SUCCESS!!! / COMPLETELY FAILED!!! verdict). Corpus
manifest auto-detects repos directly under Workspace or under
`infektedpc/`; override with `RUST_AI_MINI_WORKSPACE=...` or
`train_rust.py --workspace ...`.

## Phase-1 sandbox proof result (2026-12-22)

600 steps, 614,400 positions = 0.0566 epoch, loss 6.04 -> 3.18.
Held-out bits/char overall **2.215** (pluto 2.355, rustos 2.192,
RustyIDE 1.930, risky 2.260), **RustV whole-repo probe 2.102**
(never trained on -- generalises about as well as held files from
trained repos). FIM middle NLL/token 3.289 vs L2R 3.109 (FIM
still not beating L2R, same as Tok cycle 6), greedy FIM exact
0/12, edit-sim 0.186. Sample completions are Rust-shaped but
repetitive/wrong (`let mut c = [1;` loops, emulator identifiers
leaking into generic prompts) -- expected at 0.057 epoch / 1M
params. Receipt: `rust_phase1_receipt.json`. Next: AIO 3,000-step
run (AIO.md), then phase-2 data decision.

## Quantization eval (2026-12-22, sandbox 600-step weights)
Post-hoc rounding, no retrain (`quantize_eval.py`, receipt
`quantize_receipt.json`; held splits capped 8,192 tokens each,
identical windows per variant, fp32 capped held 2.2691 vs
receipt full 2.215): int8 per-channel 4.10MB -> 1.07MB,
delta +0.0001 bpc (free); int4 per-channel -> 0.56MB,
+0.0174; int2 +1.36 and 1-bit +0.91 (destroyed post-hoc,
needs quantization-aware training). Same verdict as
tok-ai-mini: ship int8 per-channel. Rerun on AIO
3,000/12,000-step weights for shipping numbers -- sandbox
weights are only the 600-step proof.

## Phase-2 Strandset prep + int8 pack (2026-12-22, local)

`PHASE2.md` + `phase2_strandset.py`: Strandset-Rust-v1
(Apache-2.0, public) extract/FIM/dedupe/compile-tier/split
pipeline, dry-run on synthetic fixture + real 100-row rows-API
sample (84/100 kept, ~135 est tokens/doc; 103.8MB parquet NOT
downloaded). Budget options in PHASE2.md; recommended first
phase-2 run is 10M positions (30% local / 70% public), Erin's
call. Compile tier A unproven (no sandbox rustc).
`int8_pack.py` + `INT8_PACK.md`: TOKGPTQ2 per-channel pack,
phase1 weights 4,104,604 -> 1,065,094 bytes; rerun bench on AIO
12,000-step weights for shipping numbers. Nothing pushed.

## Licence

GPL-3.0-or-later (see LICENSE). Training data and dependencies keep their own licences.
