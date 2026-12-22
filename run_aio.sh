#!/usr/bin/env bash
# rust-ai-mini AIO (Joel's box) training runner.
# Check-first, then train. Safe to interrupt (Ctrl-C / power):
# progress checkpoints every 50 steps; re-run with --resume.
#
# Usage:
#   ./run_aio.sh              # check only, print what would run
#   ./run_aio.sh train        # 3000 steps (~0.28 epoch), fresh
#   ./run_aio.sh train 600    # shorter proof run
#   ./run_aio.sh resume       # continue interrupted run (same steps)
#   STEPS=600 ./run_aio.sh resume
set -u
cd "$(dirname "$0")"
WS="${RUST_AI_MINI_WORKSPACE:-/media/infektedpc/1TB/Workspace}"
STEPS="${STEPS:-3000}"
BATCH="${BATCH:-8}"
LOG_EVERY="${LOG_EVERY:-25}"
CKPT_EVERY="${CKPT_EVERY:-50}"
LR_SCALE="${LR_SCALE:-sqrt}"
# OpenBLAS threads: AIO i5-4590S = 4 physical cores. Must be set
# before python3/numpy import. Do not oversubscribe.
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-4}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
MODE="${1:-check}"
if [ "${2:-}" != "" ]; then STEPS="$2"; fi

fail() { echo "COMPLETELY FAILED!!! $1"; exit 1; }

echo "== rust-ai-mini AIO check =="
echo "workspace (repos): $WS"
[ -d "$WS" ] || fail "workspace folder not found: $WS (is the 1TB drive mounted?)"
command -v python3 >/dev/null || fail "python3 not found"
python3 -c "import numpy; print('numpy', numpy.__version__)" \
  || fail "numpy missing: python3 -m pip install --user numpy"
for repo in pluto rustos RustyIDE risky-riscv-emulator rustv tok-ui pluto-android; do
  if [ -d "$WS/$repo" ] || [ -d "$WS/infektedpc/$repo" ]; then
    echo "repo ok: $repo"
  else
    echo "repo MISSING (will be skipped): $repo"
  fi
done
df -h . | tail -1
python3 corpus.py "$WS" | head -12 || fail "corpus manifest build failed"

if [ "$MODE" = "check" ]; then
  echo "check only. To train: ./run_aio.sh train $STEPS"
  echo "COMPLETED SUCCESS!!!"
  exit 0
fi

RESUME=""
if [ "$MODE" = "resume" ]; then RESUME="--resume"; fi
echo "== training $STEPS steps (batch $BATCH seq 128, checkpoint every $CKPT_EVERY, lr-scale $LR_SCALE, blas threads $OPENBLAS_NUM_THREADS) =="
echo "interrupt any time; resume with: STEPS=$STEPS BATCH=$BATCH ./run_aio.sh resume"
python3 train_rust.py --steps "$STEPS" --batch "$BATCH" --seq 128 \
  --lr-scale "$LR_SCALE" --log-every "$LOG_EVERY" \
  --ckpt-every "$CKPT_EVERY" \
  --workspace "$WS" $RESUME 2>&1 | tee -a rust_aio.log
STATUS=${PIPESTATUS[0]}
if [ "$STATUS" -eq 0 ]; then
  echo "COMPLETED SUCCESS!!!"
else
  echo "COMPLETELY FAILED!!! exit $STATUS (see rust_aio.log; resume: STEPS=$STEPS ./run_aio.sh resume)"
  exit "$STATUS"
fi
