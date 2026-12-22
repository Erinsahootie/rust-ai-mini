# rust-ai-mini phase 2 — Strandset prep (local, 2026-12-22)

Prep only: no training, no big download, nothing pushed. Code:
`phase2_strandset.py`, tests `tests/test_phase2_strandset.py` (6/6),
receipts `phase2_dryrun_receipt.json` (synthetic fixture) and
`phase2_sample100_receipt.json` (real 100-row fetch).

## What was verified live

- `Fortytwo-Network/Strandset-Rust-v1` is public, Apache-2.0, no
  gated terms/token. Train parquet is 103.8MB — **not** downloaded.
  A 100-row sample came through the HF datasets-server rows API
  (train split only; their test split is a held-out benchmark and
  must never be trained on).
- Real row shape: `crate_name`, `task_category`, `input_data`
  (Python-repr dict string — parsed with `ast.literal_eval`, never
  `eval`), `output_data` (JSON string).
- Real categories seen (offsets 0 and 50,000): code_generation,
  code_refactoring, code_optimization, code_review, bug_detection,
  comment_generation, docstring_generation, code_summarization,
  code_explanation, function_naming, variable_naming. No native FIM
  category in either sample — FIM is synthesised at batch time by
  the existing `train_rust.fim_sequence`, same as phase 1. (The
  extractor still keeps prefix/suffix/middle triples if a future
  source provides them.)

## Extraction rules (code only, prose dropped)

- Output code: `code` / `code_after` / `commented_code` /
  `fixed_code` (bug_detection keeps the fix, never `buggy_code`).
- Prose-output categories (docstring/summarization/explanation/
  naming): extract `input_data["code"]` as `source=input_code`.
- `code_context` is never extracted: surrounding-file text repeated
  across rows, mostly duplicate bulk.
- Gates: 80–8,000 chars, Rust-looking, no `todo!()`/
  `unimplemented!()`, ≤2% non-ASCII, markdown fences stripped.

## Dedupe / contamination / split

- Exact: sha256 of whitespace-normalised code.
- Near-dup: identifier/number-normalised word 8-gram shingles,
  Jaccard ≥ 0.85 via inverted index (a renamed template counts as
  a dup — that is the point with synthetic data).
- Contamination: local held+probe file hashes (87) blocklisted.
- Split: deterministic by `crate_name` hash, ~5% of crates held.

## Compile-verify tiers (honest, no false claims)

- A = `rustc --edition=2021 --crate-type lib` passed (std-only
  standalone). B = unverified (external crate, fragment, or no
  rustc). R = standalone but rustc rejected → dropped.
- Sandbox has **no rustc**, so every dry-run doc is tier B. Their
  claimed 94.3% compile rate is *their* number, not ours.
- Budget: rustc ≈0.2–1s/snippet. Verifying ~80k docs = 4.4–22h —
  don't. Verify a stratified 2,000-doc sample on Joel's box
  (7–33 min), estimate the rate per category, drop categories that
  verify badly, tier the rest B.

## Measured sample → budget

Two 100-row samples (offsets 0 / 50,000): kept 84 / 82 after the
`code_explanation` fix (second sample would keep ~90), avg doc
135 / 221 est. tokens (chars ÷ 2.224 phase-1 fertility). Combined
roughly: **keep-rate ~0.85, avg ~175 tokens/doc**. Sample variance
is large — re-measure on a 2,000-row fetch before committing.

Whole dataset ceiling: 191,008 rows × 0.85 × ~175 ≈ **28M unique
public tokens** (order-of-magnitude, not a promise).

| option | total positions | public (70%) | docs needed | rows to scan | AIO time est. |
|---|---|---|---|---|---|
| B first (recommended) | 10M | 7M | ~40k | ~47k | ~1.2h fast / 1.6h old |
| A (README target) | 20M | 14M | ~80k | ~94k | ~2.4h fast / 3.2h old |

AIO basis: 3,000 steps batch8 in 29 min = 1,765 tok/s; fast-trainer
+32% tok/s is a sandbox smoke number, unproven on the AIO. Steps:
10M = 2,441 steps batch32×seq128; 20M = 4,882.

Download shape at that scale: rows API is 100 rows/request
(~470–940 requests — rude and slow). One 103.8MB parquet download
is cleaner, but needs a parquet reader (sandbox has no pyarrow;
check Joel's box, or convert once and ship JSONL). Erin's call
before any big download.

## Recommended sequence (Erin's call at each gate)

1. AIO 12,000-step phase-1 run finishes; pull checker fix, remove
   `rustide` symlink, fast-trainer equal-token run
   (`BATCH=32 STEPS=3000 ./run_aio.sh train`).
2. 2,000-row fetch, re-measure keep-rate/avg tokens; rustc-verify
   a stratified sample on the box; per-category keep/drop.
3. Option B 10M-position mix (30% local / 70% Strandset), eval on
   phase-1 held + RustV probe (never Strandset test), compare
   against phase-1 1.6257 bpc (3,000-step) / 12,000-step result.
4. Only then option A or the 10,240k rung.

## Partials / not done

- No compile verification yet (no sandbox rustc) — tier A unproven.
- No training-loop wiring for JSONL docs (batch sampler mixing
  local arrays + Strandset docs is the next code step).
- Tokenizer stays phase-1 BPE771; Strandset text sanitizes the
  same lossy way (non-ASCII → space) — measured, not fixed.

## Round C — training-loop sampler wiring (local, 2026-12-22)

`phase2_sampler.py` + `phase2_train.py`, tests
`tests/test_phase2_sampler.py` (6/6), receipt
`phase2_sampler_dryrun_receipt.json`. Nothing pushed, no download,
AIO untouched.

- `MixedSampler`: local per-repo arrays (target_shares) + Strandset
  JSONL docs, quota-exact 30% local / 70% Strandset by row
  (cumulative rounding, shuffled within batch; row share ==
  position share), half L2R / half PSM FIM like phase 1.
- Strandset docs encode once into DOC_SEP-joined train/held
  streams. Held docs are never sampled (held_windows for eval);
  duplicate sha256 within/across splits is refused.
- FIM synthesised from the stream with the middle chosen inside a
  single sep-free run (middle never crosses a doc boundary;
  prefix/suffix may contain neighbour doc text — deliberate, since
  sample100 median doc ~101 est. tokens < 125 span and restricting
  FIM to long docs would bias it). Native FIM triples used when
  they fill the span, else they join the stream as text; counted.
- `train_rust.train_arm` gained `batch_fn` + `progress_path`
  (phase-2/dry runs can never clobber the phase-1 checkpoint);
  `train_rust.py --phase2-jsonl X --local-share 0.3` is the full
  manifest/eval path for a real run. `phase2_train.py` is the
  cached-arrays dry-run entry, steps>200 refused without
  `--allow-long`.
- Dry run on the real sample100 (82 train / 2 held docs, 12,151
  train tokens / 116 held): 25-batch probe exactly 30/70
  (60 local / 140 strand rows, 70 strand FIM synth, 0 fallbacks),
  then 2 train steps batch8 seq128 through train_arm, loss
  6.6815 -> 6.6177, no weights exported. Wiring proof only — the
  10M-position run (~40k docs) is still Erin's call per budget
  above.

## Round E — Strandset held eval in receipt (local, 2026-12-22)

`phase2_eval.py` + per-doc held tokens in `phase2_sampler.py`
(`held_docs_tokens`, `held_windows()`), tests
`tests/test_phase2_held_eval.py` (6/6; sampler 6/6 regression).
Nothing pushed, no download, AIO untouched.

- Why new code: `train_rust.eval_bpc` scores ctx=256 windows over
  a concatenated stream — it returns None on sample100 held
  (116 tokens) and scores across doc joins on big held sets.
  Round E scores each held doc separately in <=128-token windows
  (trained seq), first token per window context-only, DOC_SEP/FIM
  targets skipped+counted, cap 30,000 tokens with truncation
  reported. Empty/1-token held -> `bits_per_char: null` + reason,
  never fake 0. Uniform baseline bpc rides along so dry numbers
  read honestly.
- Wired into both receipts as `strandset_held_eval`:
  `phase2_train.py` dry run (`--held-cap/--held-window`) and
  `train_rust.py --phase2-jsonl` full path. Deliberately NOT
  folded into `overall_held` — different corpus, phase-1 held
  stays comparable with/without Strandset.
- Dry tiny proof (2 steps, sample100): held 2 docs / 114 tokens,
  112 scored, **bpc 4.476 vs uniform 4.5708** — wiring number on
  a 2-step model, not quality. Receipt:
  `phase2_sampler_dryrun_receipt.json`.
- Next: real phase-2 run reports Strandset held bpc next to
  phase-1 held + RustV probe; compare vs phase-1 1.6257 bpc
  (3,000-step) on the local numbers, Strandset held is its own
  axis (synthetic public Rust, expect different difficulty).

## Round R — rust cycle7-equivalent prereg (local, 2026-12-22)

`RUST_CYCLE7_PREREG.md` + `rust_cycle7_prereg.json`, tests
`tests/test_rust_cycle7_prereg.py` (2/2). Not run, no code
changed. Key point: AIO-12k (12.288M positions) is the rust
baseline, so a Tok-B-sized from-scratch run wouldn't transfer.
Arms: R1 fold SPM bundle into phase-2 B seq256 (~1.3–1.9h,
data+format confounded) / R2 continue 12k ckpt 600×8×256
(~12–18 min, PSM-continuation control +12–18 for attribution)
/ R3 from-scratch matched 12.288M (~2–3h, clean) / R4 skip
(phase-2 as planned, host L2R + cache λ=0.08 from tok round
Q). Step 0 for all: K/M/N eval of the 12k pack (~15 min,
eval only); bars fixed in prereg against that pack.
Sequencing: Tok cycle-7 B first is the cheap bundle probe.
