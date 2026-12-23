# GitHub-only fresh arm, comments stripped (2026-12-22 night)

Erin's call after phase2: the Rust IDE autocomplete isn't just
for her, so train a **fresh** model on GitHub Rust only — known-
good libraries/apps, no from-scratch OS code — with comments
stripped, and keep the 24k local model as the local specialist.
Pushed 2026-12-22 night at Erin's word (code only, no weights/data).

Why: phase2 continuation (30% local / 70% GitHub, comments in)
traded local style for general Rust — local held 1.3373 →
1.4194 bpc, RustV probe 1.3587 → 1.4349, GitHub held 1.3291,
samples still loopy. ~31.6% of that GitHub slice was English
comments/docs. This arm removes both confounds at once: no
local rows at all, no comments.

## Data

Same 16 permissive repos as phase2 (serde, anyhow, thiserror,
clap, ripgrep, fd, bat, hyperfine, rand, image, egui, wgpu,
tokio, hyper, reqwest, regex — all known-good libraries/apps,
none from-scratch OS; licenses in PHASE2_GITHUB.md).

`phase2_github.py --strip-comments` removes `//`, `///`, `//!`,
nested `/* */` and `#[doc = "..."]` / `#[doc(html_root_url…)]`
attributes with a real lexer (strings, raw strings incl.
hash-less `r"\"`, char literals and lifetimes preserved;
`#[doc(hidden)]` kept). Comment bytes become spaces so tokens
never fuse; blank runs collapse. The 2.5M-char per-repo train
cap now counts **code** chars, so comment-heavy repos
contribute more docs than in the unstripped slice; held split
is the same hash split (some held docs drop under the 200-char
floor once stripped). Remaining `//` in the slice is inside
string literals (code examples), verified.

Sandbox build from the existing clones:
**2,919 docs (2,700 train / 219 held), 15,743,320 chars
(14,587,155 train / 1,156,165 held); actual BPE
tokens 6,073,344 train / 482,576 held (smoke-run sampler). Unstripped slice was 3,216 docs /
19,707,752 chars. Receipt:
`phase2_github_nocomments_receipt.json`. The jsonl is
gitignored (`phase2_data/`) and built on the AIO by the script
below — never copied by hand.

Honest notes:

- Strings still contain English (error messages, format
  strings, code-example literals). That's code the model must
  complete, kept deliberately.
- Tokenizer is still the phase-1 local BPE (vocab 771). Same
  tokenizer = comparable bpc and no retrain; a GitHub-trained
  BPE is a possible later arm, not this one.
- Local manifest/evals still run at the end (held bpc, RustV
  probe, FIM) as **eval only** — `--local-share 0` means zero
  local training rows (sampler realized share is in the
  receipt). Expect local held to be worse than 1.3373; the
  headline metric for this arm is **GitHub held bpc** on the
  stripped held set — not comparable to phase2's 1.3291, which
  was measured on unstripped held docs.

## No-clobber

`--fresh-tag github_only_nocomments` is a fresh random-init
arm with tagged outputs, same protections as a continuation:

- `weights_rust_github_only_nocomments.bin`
- `rust_github_only_nocomments_receipt.json`
- `checkpoints/github_only_nocomments_progress.pkl`
- `checkpoints/rust_github_only_nocomments.npz`

It refuses protected phase-1/phase-2 paths (24k weights,
receipt, progress, npz, phase2 progress), refuses existing
tagged outputs unless `--resume`, requires `--phase2-jsonl`
and `--local-share 0`, and is mutually exclusive with
`--continue-from`. `--dry-run` validates and writes nothing.
The old untagged fresh command still warns loudly that it
overwrites phase-1 — don't use it.

## On the AIO (pull first)

```
bash github_only_nocomments_aio.sh
```

Build + backup only, no training. Then dry-run:

```
python3 train_rust.py --fresh-tag github_only_nocomments --phase2-jsonl phase2_data/github_rust_nocomments.jsonl --local-share 0 --steps 3000 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace --dry-run
```

Then train:

```
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 train_rust.py --fresh-tag github_only_nocomments --phase2-jsonl phase2_data/github_rust_nocomments.jsonl --local-share 0 --steps 3000 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace
```

Interrupted? Same command + `--resume` (same `--steps 3000`;
progress every 50 steps).

## Why 3000 steps / batch 32 / seq 128

- 3000 × 32 × 128 = **12,288,000 positions** ≈ 2.0 epochs of
  the 6,073,344-token stripped train slice — fresh model,
  so more than the 2441-step continuation leg, without the
  3+ epochs that made phase-1 samples loop.
- Legacy row mix (half L2R / half PSM FIM), same recipe/LR
  scaling as phase2 (Adam peak 4e-3, Muon 0.04 at batch 32),
  so data is the only change.
- Wall time estimate only: phase2's 2441 steps took 4708 s
  train time on the AIO; 3000 steps ≈ 96 min + eval, resumable
  throughout. Renice won't help (4 BLAS threads / 4 cores).
