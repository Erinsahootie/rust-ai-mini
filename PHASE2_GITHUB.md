# Phase2 GitHub Rust data (2026-12-22, corrected 2026-12-22 night)

16 permissive repos cloned shallow: serde, anyhow, thiserror, clap,
ripgrep (Unlicense/MIT), fd, bat, hyperfine, rand, image, egui, wgpu,
tokio (MIT), hyper (MIT), reqwest, regex. Rest MIT OR Apache-2.0,
license files verified.

Slice: `phase2_data/github_rust.jsonl` — builder now applies the
per-repo train cap **in-builder** (2.5M train chars/repo, greedy-fit,
deterministic sorted walk; held docs always kept, never count toward
the cap). Sandbox rebuild from the existing clones, byte-identical on
re-run: **3,216 docs (2,926 train / 290 held), 19,707,752 chars
(17,944,769 train / 1,762,983 held), ~8.86M est tokens**, dedupe vs
phase1 manifest (0 dup) + within (1), capped-out 2,352 docs. Biggest
train shares now egui/regex/tokio/wgpu at ~2.5M chars each — wgpu no
longer dominates (uncapped it was 12.3M of 35M chars, 5,567 docs).
`phase2_data/` is gitignored: the jsonl does **not** travel with a
push/pull and downloads land on Erin's iPad, not the box — build it
on the AIO with the script below.

## ⚠️ The fresh command overwrites — do not run it to continue

```
python3 train_rust.py --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace
```

Without `--continue-from` that starts from **random init** and at the
end overwrites `weights_rust_phase1.bin`, `rust_phase1_receipt.json`
and `checkpoints/rust_phase1.npz` (progress goes to
`checkpoints/phase2_progress.pkl`). It now prints a loud WARNING
saying so. To continue the trained 24k model on the GitHub mix, use
the continuation arm below — tagged `phase2_github` outputs, phase-1
files never touched, `--steps` counts **additional** steps.

## On the AIO (after Erin approves the push and pulls)

In the rust-ai-mini folder on Joel's box:

```
bash phase2_github_aio.sh
```

(`bash`, not `./` — snapshot pushes can land scripts 644.) The script
only fetches/builds/backs up, it does **not** start training: clones
the 16 repos `--depth 1` into `phase2_data/github_repos/` (skips ones
already there), runs `phase2_github.py`, `ls -lh` the jsonl, backs up
`weights_rust_phase1.bin` → `weights_rust_24000.bin` if that backup
doesn't exist, then prints the exact commands below. Last line is
`COMPLETED SUCCESS!!!` or `COMPLETELY FAILED!!!`. Safe to re-run.

Dry-run first (validates the 24k checkpoint + tagged outputs + jsonl
exists, writes nothing, trains nothing; expect `"base_step": 24000`):

```
python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace --dry-run
```

Then train:

```
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace
```

Interrupted? Re-run the same train command with `--resume` added
(same `--steps 2441`; progress checkpoints every 50 steps to
`checkpoints/phase2_github_progress.pkl`). Outputs at the end:
`weights_rust_phase2_github.bin`, `rust_phase2_github_receipt.json`,
`checkpoints/rust_phase2_github.npz`. A second fresh run with the
same tag refuses to clobber those — `--resume` it or pass a new
`--continue-tag`.

## Why 2441 steps / batch 32 / seq 128

- 2441 × 32 × 128 = 9,998,336 ≈ **10M additional positions**.
- Mix is quota-exact 30% local / 70% GitHub by row: ~3.0M local +
  ~7.0M GitHub positions. GitHub train slice is ~8.1M est tokens
  (17.94M chars), so ~0.87 epoch of the new data — one solid pass
  without memorising it, local Rust kept in the mix so it doesn't
  drift off Joel's code. Held GitHub docs (290) are never trained
  on; they report as a separate held bpc in the receipt.
- Legacy row mix (half L2R / half PSM FIM, seq 128) — same recipe as
  the 24k leg, only the data changes, so the held-bpc comparison
  stays clean. (cycle7 also works with `--row-mix cycle7`;
  psm_control stays local-only.)
- LR/optimizer semantics: **fresh WSD schedule over the 2441-step
  horizon** (the 24k schedule had decayed to its floor) — 10-step
  warmup to peak, flat, cosine decay over the last 20% to 10% of
  peak. Peak at batch 32 with default `--lr-scale sqrt`:
  Adam 2e-3×√(32/8) = **4e-3**, Muon 0.02×2 = **0.04**. Optimizer
  moments **reset** by default (`--continue-optimizer carry` keeps
  them); data RNG state carries from the checkpoint. That re-warm
  is a deliberate new training leg, not a gentle fine-tune — for a
  gentler peak (Adam 2e-3 / Muon 0.02, same as batch-8 phase 1) add
  `--lr-scale none`.
- Wall time is an estimate only: batch-8 3000 steps took ~29 min on
  the AIO; this leg is ~3.3× the positions at batch 32, so roughly
  1–1.5 h class, resumable throughout.
