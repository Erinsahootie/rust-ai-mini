"""Phase-2 training entry: local arrays + Strandset JSONL, 30/70 mix.

Local-only (2026-12-22). Default is a TINY dry run (2 steps) proving
the sampler feeds train_arm end to end on the real sample100 JSONL +
cached phase-1 encoded arrays -- no manifest rescan, no download, no
weights written, checkpoint goes to checkpoints/phase2_dryrun_*
(never the phase-1 progress file). A real run is Erin's call after
the 10M-position budget in PHASE2.md; steps >200 need --allow-long
so a dry run can never silently become a long train.

Usage:
  python3 phase2_train.py [--jsonl phase2_data/strandset_sample100.jsonl]
      [--steps 2] [--batch 8] [--seq 128] [--local-share 0.3]
      [--receipt phase2_sampler_dryrun_receipt.json] [--allow-long]
Real AIO run shape (later, her word): batch32 seq128, 2,441 steps =
10M positions, ~40k Strandset docs; use train_rust.py --phase2-jsonl
for the full manifest/eval/receipt path there.
"""
import argparse, json, os, time

import numpy as np

from model2 import forward
from phase2_eval import eval_strand_held
from phase2_sampler import MixedSampler, load_strandset_jsonl
from train_rust import CFG, FimBPE, train_arm


def load_local():
    manifest = json.load(open("corpus_manifest.json"))
    shares = manifest["target_shares"]
    arrays = {}
    for repo, share in shares.items():
        path = f"encoded/{repo}_train.npy"
        if share > 0 and os.path.exists(path):
            arrays[repo] = {"train": np.load(path, mmap_mode="r")}
    if not arrays:
        raise SystemExit("no cached encoded/*_train.npy; run "
                         "train_rust.py --data-only first")
    return arrays, shares


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl",
                    default="phase2_data/strandset_sample100.jsonl")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=128)
    ap.add_argument("--local-share", type=float, default=0.3)
    ap.add_argument("--receipt",
                    default="phase2_sampler_dryrun_receipt.json")
    ap.add_argument("--held-cap", type=int, default=30000,
                    help="max Strandset held tokens scored in the "
                         "receipt (per-doc windows, phase2_eval)")
    ap.add_argument("--held-window", type=int, default=128,
                    help="held eval window (trained seq; <=ctx)")
    ap.add_argument("--allow-long", action="store_true",
                    help="required for steps>200 (real run, Erin's "
                         "call); default dry run is tiny")
    args = ap.parse_args()
    if args.steps > 200 and not args.allow_long:
        raise SystemExit(f"refusing {args.steps} steps without "
                         f"--allow-long (dry-run guard)")
    t0 = time.time()
    merges = [tuple(m) for m in
              json.load(open("tokenizer/rust_bpe768.json"))["merges"]]
    bpe = FimBPE(merges)
    arrays, shares = load_local()
    strand = load_strandset_jsonl(args.jsonl, bpe.encode)
    sampler = MixedSampler(arrays, shares, strand,
                           local_share=args.local_share)
    print("sampler", json.dumps(sampler.stats()), flush=True)
    # sampler-only probe first: 25 batches, share/FIM accounting,
    # before any training step touches the model
    rng = np.random.default_rng(7)
    for _ in range(25):
        idx, tgt = sampler.make_batch(rng, args.batch, args.seq)
        assert idx.shape == (args.batch, args.seq)
        assert int(idx.max()) < 771 and int(tgt.max()) < 771
    probe = sampler.stats()
    print("probe 25 batches", json.dumps(probe), flush=True)
    # fresh sampler for the train steps so counts are the run's own
    sampler = MixedSampler(arrays, shares, strand,
                           local_share=args.local_share)
    p, losses, secs, sampling = train_arm(
        arrays, shares, args.steps, args.batch, args.seq,
        log_every=1, ckpt_every=max(1, args.steps), prefetch=0,
        batch_fn=sampler.make_batch,
        progress_path="checkpoints/phase2_dryrun_progress.pkl")
    # Round E: Strandset held eval in the receipt. On the 2-step
    # dry model this is a wiring number near uniform bpc, not
    # quality -- the receipt carries uniform_bits_per_char so
    # nobody misreads it.
    p32 = {k: x.astype(np.float32) for k, x in p.items()}
    held_eval = eval_strand_held(p32, bpe, strand, CFG, forward,
                                 window=args.held_window,
                                 cap_tokens=args.held_cap)
    print("strandset held eval", json.dumps(held_eval), flush=True)
    receipt = dict(
        kind="phase2_sampler_dryrun", local_only=True,
        note="tiny wiring proof on sample100 JSONL; NOT a training "
             "run, no weights exported, nothing pushed, AIO "
             "untouched; real 10M-position run is Erin's call "
             "(PHASE2.md budget)",
        jsonl=args.jsonl, steps=args.steps, batch=args.batch,
        seq=args.seq, positions=args.steps * args.batch * args.seq,
        local_share=args.local_share,
        probe_25_batches=probe,
        train_sampler=sampler.stats(),
        losses=[round(float(x), 4) for x in losses],
        train_seconds=round(secs, 2),
        held_tokens_never_trained=int(len(strand.held_stream)),
        strandset_held_eval=held_eval,
        total_seconds=round(time.time() - t0, 2),
        at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt, indent=1))
    print("VERDICT phase2 sampler dry-run done: "
          f"{args.steps} steps, local share realized "
          f"{receipt['train_sampler']['local_share_realized']} "
          f"(probe {probe['local_share_realized']}), "
          f"loss {receipt['losses']}")


if __name__ == "__main__":
    main()
