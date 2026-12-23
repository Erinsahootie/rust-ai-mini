#!/usr/bin/env bash
# github-only fresh arm data for the AIO: build + backup ONLY.
# This script does NOT start training; it prints the exact
# dry-run + train commands to run next.
#
#   bash github_only_nocomments_aio.sh
#
# (bash, not ./, because snapshot pushes can land scripts 644.)
# Builds phase2_data/github_rust_nocomments.jsonl from the 16
# permissive clones (comments/doc-comments stripped, cap counts
# code chars) -- gitignored, built on this box, never copied by
# hand. If the clones are missing it runs phase2_github_aio.sh
# first (fetch + unstripped build + backup). Backs up
# weights_rust_phase1.bin -> weights_rust_24000.bin if that
# backup does not exist yet. Safe to re-run.
set -u
cd "$(dirname "$0")"

fail() { echo "COMPLETELY FAILED!!! $1"; exit 1; }

echo "== github-only nocomments data: build + backup (no training) =="
command -v python3 >/dev/null || fail "python3 not found"
[ -f train_rust.py ] || fail "train_rust.py not here; run from the rust-ai-mini folder"
[ -f phase2_github.py ] || fail "phase2_github.py missing; pull first"
grep -q "fresh-tag" train_rust.py \
  || fail "train_rust.py has no --fresh-tag; pull the github-only prep first"

if [ ! -d phase2_data/github_repos/serde ]; then
  echo "clones missing; running phase2_github_aio.sh first"
  bash phase2_github_aio.sh || fail "phase2_github_aio.sh failed"
fi

echo "== building comment-stripped slice (2.5M code chars/repo cap) =="
python3 phase2_github.py --strip-comments \
  --out phase2_data/github_rust_nocomments.jsonl \
  --receipt phase2_github_nocomments_receipt.json \
  || fail "phase2_github.py --strip-comments build failed"
[ -s phase2_data/github_rust_nocomments.jsonl ] \
  || fail "phase2_data/github_rust_nocomments.jsonl missing/empty after build"
ls -lh phase2_data/github_rust_nocomments.jsonl

if [ -f weights_rust_24000.bin ]; then
  echo "backup ok (already here): weights_rust_24000.bin"
elif [ -f weights_rust_phase1.bin ]; then
  cp -a weights_rust_phase1.bin weights_rust_24000.bin \
    || fail "backup copy weights_rust_phase1.bin -> weights_rust_24000.bin failed"
  echo "backed up: weights_rust_phase1.bin -> weights_rust_24000.bin"
else
  echo "note: no weights_rust_phase1.bin here, nothing to back up"
fi
ls -lh weights_rust_24000.bin checkpoints/rust_phase1_progress.pkl 2>/dev/null || true

cat <<'EOF'

== next: fresh github-only train (random init, local-share 0) ==
Dry-run first (validates tagged outputs, writes nothing):
  python3 train_rust.py --fresh-tag github_only_nocomments --phase2-jsonl phase2_data/github_rust_nocomments.jsonl --local-share 0 --steps 3000 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace --dry-run

Then train (3000 steps = 12.288M positions, ~1.9 epoch of the
stripped train slice; outputs weights_rust_github_only_nocomments.bin,
rust_github_only_nocomments_receipt.json,
checkpoints/github_only_nocomments_progress.pkl -- the 24k local
model and phase2_github outputs are never touched):
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 train_rust.py --fresh-tag github_only_nocomments --phase2-jsonl phase2_data/github_rust_nocomments.jsonl --local-share 0 --steps 3000 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace

Interrupted? Re-run that same train command with --resume added
(same --steps 3000). A fresh re-run without --resume refuses to
clobber the tagged outputs; use a new --fresh-tag for a new arm.
EOF
echo "COMPLETED SUCCESS!!!"
