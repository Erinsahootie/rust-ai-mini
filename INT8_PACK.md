# Int8 shipping pack — TOKGPTQ2 (local, 2026-12-22)

`int8_pack.py` (identical copy in rust-ai-mini; same model2 shape).
Format spec is in the module docstring — that is the contract a Tok
IDE loader implements. This file is the why + measured numbers.

## Why int8 per-channel

Post-hoc, no retrain (`quantize_receipt.json` both repos):
tok cycle6 int8-channel Δ −0.0001 bpc, rust phase1 Δ +0.0001 bpc,
4.10MB → 1.07MB. Int4-channel costs +0.017 (rust) / +0.040 (tok)
bpc; int2 and 1-bit destroy quality post-hoc (would need QAT).
Ship int8; revisit int4 only with quantization-aware training.

## Measured packs (sandbox, shared CPU — timings noisy)

| weights | fp32 | int8 pack | ratio | logits argmax | max weight err |
|---|---|---|---|---|---|
| tok cycle6 | 4,104,747 | 1,065,237 | 3.85× | same (seq128) | 0.00182 |
| rust phase1 (600-step) | 4,104,604 | 1,065,094 | 3.85× | same (seq128) | 0.00230 |

Receipts: `int8_pack_receipt.json` in each repo. Load+dequant
median ~0.02s both formats in sandbox (dequant cost ≈ bandwidth
saved at this size); forward seq128 batch1 ~0.10–0.19s either way
— **no speed claim**: compute stays float32 after dequant-on-load
until the Tok runtime grows int8 kernels. The win is embedding
size (1.07MB in the IDE binary/assets), download, and cache.

Rust numbers are from 600-step sandbox weights; rerun
`python3 int8_pack.py bench <weights>` on the AIO 12,000-step
weights for shipping numbers. Same for tok after cycle 7.

## Format decisions

- Magic `TOKGPTQ2`; Q1 was the old per-tensor char-model pack
  (`quantize.py`, weights_int8.bin) — never reuse a magic.
- Header/merges/tokens mirror TOKGPT02, plus an explicit
  `n_tokens`: TOKGPT02 files carry 771 token strings (incl. FIM
  specials) but `load2` rebuilds a 768-token BPE, so trusting
  `vocab` for the string count misaligns the payload (found by
  the first bench run failing). Packing restores the three known
  FIM special strings when `vocab - len(tokens) == 3`.
- Tensors in `model2.order(cfg)`, shapes derived from cfg (no
  names table), per-tensor kind byte (0 fp32 / 1 int8-channel),
  axis byte, u16 scale count, f32 scales, int8 payload.
  tok_emb per-row, other matrices per output column, 1-D fp32.
- CRC32 trailer; loader refuses bad magic, CRC mismatch,
  truncation, trailing bytes, bad channel headers (tested).
- Symmetric scales `max|w|/127`, zero channel → scale 1.

## IDE embedding checklist (next, not done here)

1. Tok loader for Q2 per docstring pseudocode; parity test vs
   `load_int8` logits on a fixed prompt.
2. Embed pack as asset; verify CRC at startup, fall back to
   no-autocomplete (never crash the IDE) on mismatch.
3. KV-cache single-token step (cycle3 machinery) — forward here
   is full seq128 recompute, ~0.1s sandbox; autocomplete needs
   incremental decode, that is the real latency lever, not int8.
4. Int8 kernels only if profiling on Joel's box says matmul-bound
   after KV cache.

## Inspector — pack_inspect.py (round X, 2026-12-22, local)

Stdlib-only structural walk of TOKGPTQ2 **and** TOKGPT02
(identical copy in both repos, like `int8_pack.py`): magic/cfg/
flags, merge-id construction order, token count vs vocab + FIM
tail, full tensor table (offsets/kind/axis/scales), scale
finite>0, no int8 `-128`, fp32 finite, exact payload end
(trailing bytes on TOKGPT02 are an error here — `load2` ignores
them), CRC32 stored vs computed, sha256 identity. Corrupt input
reports `{offset, error}` list, never raises; exit 0/2/3.
Beyond `ide_host` header+CRC-bool and `load_int8` first-exception:
use it when a pack arrives from the AIO, before step-0 eval, or
before embedding. Tests `tests/test_pack_inspect.py` 5/5 both
repos, incl. semantic corruption with CRC repaired (only the
structural checks catch it) and both real sandbox packs.

```bash
python3 pack_inspect.py --expect-params 1024000 \
  --expect-cfg vocab=771,d=224,layers=2,heads=7,ctx=256,mlp=496 \
  weights_rust_phase1.int8.bin
python3 pack_inspect.py --json <pack>   # full tensor table
```
