#!/usr/bin/env bash
# phase2 GitHub Rust data for the AIO (Joel's box): fetch +
# build + backup ONLY. This script does NOT start training;
# it prints the exact continuation command to run next.
#
#   bash phase2_github_aio.sh
#
# (bash, not ./, because snapshot pushes can land scripts 644.)
# Clones the 16 permissive repos shallow into
# phase2_data/github_repos/ (skips ones already there), builds
# the capped slice phase2_data/github_rust.jsonl in place --
# the jsonl is gitignored and downloads land on Erin's iPad,
# so it must be built on this box, never copied by hand --
# and backs up weights_rust_phase1.bin to
# weights_rust_24000.bin if that backup does not exist yet.
# Safe to re-run: existing clones and backup are left alone.
set -u
cd "$(dirname "$0")"

fail() { echo "COMPLETELY FAILED!!! $1"; exit 1; }

echo "== phase2 github data: fetch + build + backup (no training) =="
command -v git >/dev/null || fail "git not found"
command -v python3 >/dev/null || fail "python3 not found"
[ -f train_rust.py ] || fail "train_rust.py not here; run from the rust-ai-mini folder"
[ -f phase2_github.py ] || fail "phase2_github.py missing; pull first"
[ -f checkpoints/rust_phase1_progress.pkl ] \
  || fail "checkpoints/rust_phase1_progress.pkl missing; the continuation needs the trained checkpoint on this box"
ls -lh checkpoints/rust_phase1_progress.pkl

mkdir -p phase2_data/github_repos || fail "cannot create phase2_data/github_repos"
# name github-owner/repo -- all MIT / Apache-2.0 / Unlicense,
# license files verified 2026-12-22 (see PHASE2_GITHUB.md)
for pair in \
  "serde serde-rs/serde" \
  "anyhow dtolnay/anyhow" \
  "thiserror dtolnay/thiserror" \
  "clap clap-rs/clap" \
  "ripgrep BurntSushi/ripgrep" \
  "fd sharkdp/fd" \
  "bat sharkdp/bat" \
  "hyperfine sharkdp/hyperfine" \
  "rand rust-random/rand" \
  "image image-rs/image" \
  "egui emilk/egui" \
  "wgpu gfx-rs/wgpu" \
  "tokio tokio-rs/tokio" \
  "hyper hyperium/hyper" \
  "reqwest seanmonstar/reqwest" \
  "regex rust-lang/regex"
do
  set -- $pair
  name="$1"; slug="$2"
  if [ -d "phase2_data/github_repos/$name/.git" ]; then
    echo "clone ok (already here): $name"
  elif [ -e "phase2_data/github_repos/$name" ]; then
    fail "phase2_data/github_repos/$name exists but is not a git clone; move it aside and re-run"
  else
    echo "cloning $slug -> phase2_data/github_repos/$name"
    git clone --depth 1 "https://github.com/$slug.git" \
      "phase2_data/github_repos/$name" \
      || fail "clone failed: $slug (network? re-run resumes, finished clones are skipped)"
  fi
done

echo "== building capped slice (2.5M train chars/repo cap) =="
python3 phase2_github.py || fail "phase2_github.py build failed"
[ -s phase2_data/github_rust.jsonl ] || fail "phase2_data/github_rust.jsonl missing/empty after build"
ls -lh phase2_data/github_rust.jsonl

if [ -f weights_rust_24000.bin ]; then
  echo "backup ok (already here): weights_rust_24000.bin"
elif [ -f weights_rust_phase1.bin ]; then
  cp -a weights_rust_phase1.bin weights_rust_24000.bin \
    || fail "backup copy weights_rust_phase1.bin -> weights_rust_24000.bin failed"
  echo "backed up: weights_rust_phase1.bin -> weights_rust_24000.bin"
else
  echo "note: no weights_rust_phase1.bin here, nothing to back up (continuation reads the progress checkpoint, not the .bin)"
fi
ls -lh weights_rust_24000.bin 2>/dev/null || true

cat <<'EOF'

== next: continue the trained model on the github mix ==
Dry-run first (validates source + tagged outputs, writes nothing):
  python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace --dry-run

Then train (+2441 steps = ~10M positions, 30% local / 70% github;
outputs weights_rust_phase2_github.bin, rust_phase2_github_receipt.json,
checkpoints/phase2_github_progress.pkl -- phase-1 files untouched):
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python3 train_rust.py --continue-from checkpoints/rust_phase1_progress.pkl --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace

Interrupted? Re-run that same train command with --resume added.
Do NOT drop --continue-from: without it the run starts fresh and
overwrites weights_rust_phase1.bin / rust_phase1_receipt.json.
EOF
echo "COMPLETED SUCCESS!!!"
