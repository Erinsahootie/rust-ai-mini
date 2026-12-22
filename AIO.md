# Train rust-ai-mini on the AIO (Joel's box) — follow-along

Erin, 2026-12-22: she'll train the Rust one on her AIO
(i5-4590S 4-core, 10GB RAM, numpy 2.2.4). Sandbox phase-1 proof
(600 steps) runs first; the AIO run is the longer one.

## 0. Get the code onto the box (one-time)

Repo `Erinsahootie/rust-ai-mini` was created by Erin 2026-12-22
(public, main). Push still needs Erin's explicit push word:

1. Erin: say "push rust-ai-mini".
2. Hootie pushes this folder.
3. On the AIO terminal:
   ```bash
   cd /media/infektedpc/1TB/Workspace
   git clone https://github.com/Erinsahootie/rust-ai-mini
   cd rust-ai-mini
   chmod +x run_aio.sh
   ```
   (`chmod` needed because snapshot pushes lose file modes.)

Corpus repos must sit under `/media/infektedpc/1TB/Workspace/`
(directly, or under `infektedpc/` — both auto-detected):
`pluto rustos RustyIDE risky-riscv-emulator rustv tok-ui
pluto-android`. Missing ones are skipped with a warning,
but pluto/rustos/RustyIDE/risky/rustv should all be there.
Nothing is copied; the manifest reads them in place.

## 1. Check first (2 minutes, no training)

```bash
cd /media/infektedpc/1TB/Workspace/rust-ai-mini
./run_aio.sh
```

Success looks like: numpy version printed, `repo ok:` lines,
manifest counts near **665 files / 26,558,893 chars** (exact
numbers move as the repos change — that's fine), last line
`COMPLETED SUCCESS!!!`.

## 2. Train

Recommended AIO run — 3,000 steps = 3,072,000 token positions
≈ 0.28 epoch of the 10.85M unique train tokens:

```bash
./run_aio.sh train
```

Shorter proof first if you want (600 steps, same as sandbox):

```bash
./run_aio.sh train 600
```

Progress prints every 25 steps with loss + ETA:
`rust phase1 step 475/3000 loss 3.441 elapsed 1935s eta ...`.
Sandbox pace was ~4.1 s/step (600 steps ≈ 41 min); the AIO with
OpenBLAS should be faster — the ETA line tells the truth after
the first 25 steps. First run also trains the tokenizer
(~4 min sandbox) and encodes the corpus (~20 s); both are cached
for later runs.

## 3. Interrupt / resume

Ctrl-C, close the terminal, power loss — progress checkpoints
every 50 steps to `checkpoints/rust_phase1_progress.pkl`.
Resume with the **same step count**:

```bash
STEPS=3000 ./run_aio.sh resume
```

## 4. Done looks like

Last lines: `VERDICT phase1 proof done: held bpc ..., rustv probe
..., FIM middle NLL ...` then `COMPLETED SUCCESS!!!`.
Files produced: `rust_phase1_receipt.json`,
`weights_rust_phase1.bin` (gitignored, ~4.1MB),
`checkpoints/rust_phase1.npz`. Photo/paste the VERDICT line back
to Hootie — that's the proof. Weights stay on the box unless Erin
says to move them.

## Troubleshooting

- `COMPLETELY FAILED!!! workspace folder not found` — 1TB drive
  not mounted, or repos elsewhere:
  `RUST_AI_MINI_WORKSPACE=/path/to/Workspace ./run_aio.sh`
- `repo MISSING` — folder name differs; rename or symlink it to
  one of the names in step 0, or accept the skip (manifest notes it).
- numpy missing — `python3 -m pip install --user numpy`
  (box already has 2.2.4 per tok-ai-mini proof).
- Loss stuck near 6.6 — that's ln(771), untrained; it should fall
  below ~5.4 by step 25 and ~4.0 by step 150 (sandbox numbers).
- Out of memory — shouldn't happen (model 1M params, encoded
  corpus ~90MB); close Pluto/browser tabs and resume.

## Fast trainer (2026-12-22, local, not pushed)
Do NOT pull while a train is running (bash reads run_aio.sh).
After current run finishes + pull: Muon NS float32, RoPE fp32,
batch prefetch, cadence options, OpenBLAS threads=4 exported.
Next run: `BATCH=32 STEPS=3000 ./run_aio.sh train`
(= equal tokens to 12000 steps x batch8, LR sqrt-scaled x2).
Equal-token comparison vs old shape is the honest speedup test;
watch loss first 50 steps at new LR scale.
