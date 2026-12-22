# Rust cycle-7-equivalent pre-registration — round R

Local only, 2026-12-22. **Not run, no code changed.** AIO
untouched, nothing pushed. Twin: `rust_cycle7_prereg.json`
(arithmetic in `tests/test_rust_cycle7_prereg.py`). Prices how
the Tok cycle-7 bundle (SPM-heavy, middle-only loss, block
spans, seq256 — tok-ai-model/CYCLE7_PREREG.md) would apply to
rust-ai-mini, given two moving parts Tok doesn't have: the AIO
12,000-step phase-1 run and phase-2 Strandset. Erin picks;
default stays PSM, cap16.

## Rust baselines (sandbox phase-1 pack, 600 steps — NOT the AIO pack)

K/M protocols on `rust_phase1` (ide_fim_eval3/4 receipts):
SPM suffix gain vs empty/shuffled/wrong = +0.0010/+0.0004/
+0.0524 (K1 fails, same as Tok); greedy sim drop real→wrong
0.0049 (K3 fails); L2R TF 3.1012 vs SPM 3.2330, sim 0.2767 vs
0.2545; join gap-closed negative (PSM −0.0871); stop argmax 0.
AIO 3,000-step held bpc 1.6257; 12k result pending. **The 12k
pack has no K/M numbers yet** — measuring them (eval only,
~15 min, same protocols) is step 0 for every arm below, and
the completion/guard bars are formulas against that pack,
fixed here before it is measured.

## Why rust ≠ Tok cycle 7 (the interaction)

Tok B retrains from scratch at 2× cycle-6 positions
(600×8×256 = 1.23M). Rust's live baseline is AIO 12k:
12,000×8×128 = 12.288M positions (~1.13 epochs of the 10.85M
unique local pool), 10× Tok B. A from-scratch 1.23M rust run
would be a far weaker pack than the one Erin already has —
suffix verdicts on it would not transfer. So the honest arms:

| arm | shape | AIO est. | attribution |
|---|---|---|---|
| R1 fold into phase-2 B | phase-2 10M pos, seq256 batch32 = 1,221 steps, SPM bundle, 30/70 local/Strandset | ~1.3–1.9h total (phase-2 B alone ~1.2–1.6h; seq256 attention premium unmeasured) | confounds new data + format; cheapest, one run |
| R2 continue 12k ckpt | +600×8×256 SPM bundle, local data only | ~12–18 min + eval | confounds extra training; add PSM-continuation control (+12–18 min) to isolate format |
| R3 from-scratch matched | 6,000×8×256 = 12.288M pos, local only | ~2–3h | cleanest; duplicates the 12k run's budget |
| R4 skip | phase-2 as planned (seq128, half L2R/half PSM), host L2R + cache λ=0.08 (round Q) | phase-2 only | suffix edits unserved, same as Tok L2R flip |

Estimates from 0.58 s/step batch8 seq128 AIO, seq256 ~2×,
range ×1.5 (same basis as Tok prereg; fasttrain batch32 AIO
speedup unproven, not claimed). Gate: time first 20 steps,
>2 s/step (batch8 seq256) stop and re-price.

## Recipe (any arm; fixed before any run)

Cfg/tokenizer unchanged (vocab771 FIM, d224 L2 ctx256,
1,024,000 params). Row mix L2R 2 / SPM-FIM 5 / PSM-FIM 1 per
batch8 (batch32: 8/20/4), block-aligned spans (whole
statement/block, brace-depth matched, middle 12–43, min_ctx
20), middle-only loss on FIM rows `middle_weight=2.0`, L2R
weight 1. Held/probe sets untouched (RustV probe never
trained; Strandset test split never trained, R1). Primary
endpoint = final checkpoint; intermediates descriptive.
Code owed before R1/R2 (not done in R): sampler row-mix +
middle-only loss weights in phase2_sampler/train_rust
(currently half L2R/half PSM, loss everywhere, seq128);
block-span picker for Rust; continuation entry that cannot
clobber the 12k checkpoint (R2).

## Success bars (fixed now; K/M/N reused, rust pack)

Eval: ide_fim_eval3 (K) + eval4 (M join, N stop) + eval5
(caps) on the new int8 pack, same held cases, Q2-elf parity
first. Baselines = AIO-12k pack measured in step 0.

1. **Suffix use (primary, both):** K1 SPM real-suffix TF gain
   ≥0.02 vs empty AND shuffled AND wrong; K3 greedy sim
   (cap16) drop ≥0.01 real→wrong.
2. **Completion:** SPM sim ≥ 12k-pack L2R sim − 0.01 and SPM
   TF NLL ≤ 12k-pack L2R TF + 0.02.
3. **Join:** SPM cap16 gap-closed > 0.
4. **Stop:** argmax-stop ≥0.5 and stop-by-32 ≥0.5, else
   cap16 stays regardless.
5. **Guards:** L2R TF ≤ 12k L2R TF + 0.02; phase-1 held bpc
   within +0.02 of 12k; RustV probe bpc within +0.02 of 12k
   (R1 also: Strandset held reported, no bar — new axis).
Verdicts mirror Tok: `suffix_use_taught` (1+2+3) /
`completion_only` (2 only) / `no_gain` (2 fails → keep 12k
pack, L2R-vs-PSM on M evidence). R1 caveat: even
`suffix_use_taught` cannot credit format over Strandset data;
R2-without-control cannot credit format over extra steps.
Only R2+control or R3 attribute cleanly — priced above.

## Sequencing note

Tok cycle-7 B (12–18 min) is the cheap dose probe for the
bundle itself. If Tok B fails K1, R1/R2 rust spend is hard to
justify; if Tok B clears, R2+control (~24–36 min) is the
cheapest rust attribution. R1 only makes sense if Erin wants
phase-2 B anyway and accepts confounded credit.

## Round S implementation status (2026-12-22, local only)

Code owed above, now implemented and unit-tested, **not run**
(no training, AIO untouched, nothing pushed):

- `phase2_sampler.py`: `row_mix="cycle7"` (default `"legacy"`,
  unchanged incl. RNG order) — L2R2/SPM5/PSM1 per batch8,
  8/20/4 per batch32 (batch must divide by 4), middle 12–43,
  min_ctx 20 at seq128/256, middle-only weights
  (middle+doc-sep × `middle_weight=2.0`, L2R 1), block-aligned
  span picker for Rust when BPE pieces supplied (tier
  block/line/any/native counted in sampler stats), native FIM
  triples fitted in SPM/PSM order with weights, source quota
  (30/70) unchanged. `make_batch` returns `(idx, tgt, w)`.
- `model2.py`: `loss_weights` ported from tok-ai-model
  (normalised by weight sum fwd+bwd; None = plain mean,
  identical; invalid weights refused).
- `train_rust.py`: `--row-mix {legacy,cycle7}` (default
  legacy), `--middle-weight 2.0`; local `make_batch` cycle7
  path; `train_arm` consumes `(idx,tgt,w)` and refuses a
  cycle7 batch without weights; receipt records row_mix.
  `--row-mix cycle7 --resume` is **refused**: the R2
  continuation entry that cannot clobber the 12k checkpoint is
  still owed, so resume-into-new-recipe cannot happen by
  accident.
- Tests: `tests/test_cycle7_sampler.py` 7/7 (exact kinds,
  SPM/PSM order, weight tails, seq256, block tier, legacy
  shape, weighted-loss math + finite-difference grad);
  phase2 sampler 6/6, fasttrain 7/7, prereg 2/2 re-run green.

Still owed before any arm: step-0 eval of the 12k pack,
R2 continuation entry, Erin's arm pick. Default stays PSM
cap16 at the seam; this code changes no default anywhere.

## Round U implementation status (2026-12-22, local only)

R2 continuation entry implemented + unit-tested, **not run**
(no training, AIO untouched, nothing pushed;
`tests/test_r2_continuation.py` 6/6):

- `train_rust.py --continue-from <progress.pkl>`: source is
  read-only (validated: params/shapes/finite/base step,
  sha256 recorded in receipt; deep-copied, never mutated).
  `--steps` counts **additional** steps. LR = fresh WSD over
  the continuation horizon, Adam bias correction local;
  optimizer moments **reset** by default
  (`--continue-optimizer carry` is explicit); data RNG state
  carries from the source. Global step = base + local in
  logs, progress, receipt (`continuation` block).
- No-clobber, checked before any corpus/training work:
  outputs default to a tagged namespace
  (`checkpoints/r2_cycle7_progress.pkl`,
  `weights_rust_r2_cycle7.bin`, `rust_r2_cycle7_receipt.json`,
  `checkpoints/rust_r2_cycle7.npz`; control tag
  `r2_psm_control`). Any output resolving (symlinks too)
  onto the source, the phase-1 progress/weights/receipt/npz,
  phase-2 progress, or another output is refused. Fresh run
  refuses if its own outputs exist; `--resume` continues
  only its own tag and refuses a base-step mismatch.
  `--continue-from` + `--phase2-jsonl` refused (R2 local;
  R1 is the separate fold-in arm). Legacy `--resume` and
  from-scratch paths unchanged.
- `--row-mix psm_control` (matched control, continuation
  only): half L2R / half PSM, same cycle7 span geometry
  (block spans, middle 12–43), loss everywhere. So R2 bundle
  vs control match on steps/batch/seq/spans/LR and differ
  only in mix/format/loss — clean bundle attribution.
- `--dry-run` (continuation only): validates source + plan,
  prints both, writes nothing, trains nothing.

Future AIO commands (Erin's pick, after step-0 12k eval;
**do not run in the sandbox** — its source is the 600-step
pack, and do not pull/run while the 12k train is live):

```bash
cd /media/infektedpc/1TB/Workspace/rust-ai-mini
# check first, both arms, writes nothing:
python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --row-mix cycle7 --steps 600 --batch 8 --seq 256 --dry-run
python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --row-mix psm_control --steps 600 --batch 8 --seq 256 --dry-run
# then, only on Erin's word, same commands without --dry-run
# (~12-18 min each est.; gate: >2 s/step in first 20, stop)
```

Still owed: step-0 eval of the 12k pack, Erin's arm pick
(R1/R2+control/R3/R4 above). Default stays PSM cap16.

## Rounds W+X implementation status (2026-12-22, local only)

Step-0 harness + pack tooling implemented and unit-tested,
**not run as an eval** (no training, AIO untouched, nothing
pushed; sandbox loadavg >5/4 cores, so no latency round either):

- X `pack_inspect.py` (identical in rust-ai-mini + tok-ai-model,
  stdlib only): TOKGPTQ2/TOKGPT02 structural walk with offsets
  — cfg/flags, merge order, tokens/FIM tail, tensor table,
  scales finite>0, no `-128`, fp32 finite, trailing/truncation,
  CRC32, sha256. Exit 0/2/3. Tests 5/5 in both repos.
- W `tok-ai-model/step0_rust.py`: one-pack rust-only K+M/N+O
  (eval3/4/5 functions, same 80 cases) + held/probe bpc
  (cap 30000), pack identity in receipt, flat `baselines` in
  prereg-bar shape, O-vs-M replication check, `--compare`
  applies bars 1-5 above mechanically. Default dry-run writes
  nothing and validates: inspector OK, cfg/params exact, pack
  merges == `rust_bpe768.json`, elf + encoded splits present,
  cases=80, receipt free (no overwrite, never onto the pack).
  Dry-run proven on the sandbox 600-step pack from /tmp;
  K/M/bpc entrypoints smoke-tested on 2 cases / cap600.
  Tests `tok-ai-model/tests/test_step0_rust.py` 5/5.
  Estimate 8-15 min for `--run` (864 elf calls + ~1200 TF).

When the 12k pack exists (Erin's word; pack copied in under a
new name in the sandbox, or on the AIO with both repos + elf):

```bash
cd ~/workspace/tok-ai-model   # sandbox path; AIO: Workspace/tok-ai-model
python3 step0_rust.py --pack <aio12k.int8.bin> --label aio12k
# dry-run OK first, then:
python3 step0_rust.py --pack <aio12k.int8.bin> --label aio12k --run
```

Still owed: the step-0 run itself, Erin's arm pick. Default
stays PSM cap16.
