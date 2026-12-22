"""Round E: Strandset held eval (phase2_eval) + receipt wiring.

Stub-logits tests pin the bpc math exactly (uniform logits ->
nll=log(vocab)); the real sample100 test proves the tiny held set
(2 docs, 114 non-sep tokens) that eval_bpc(ctx256) would return
None on now scores finite with real init params + real forward.
"""
import json, math, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from phase2_eval import eval_strand_held, held_windows
from phase2_sampler import DOC_SEP, load_strandset_jsonl

CFG = dict(vocab=771, ctx=256)


class FakeBPE:
    # token i has length 1+(i%3): chars != tokens, catches bpc bugs
    tokens = ["x" * (1 + i % 3) for i in range(771)]


def enc(text):
    return [1 + (ord(c) % 90) for c in text]


def _strand(docs):
    fd, path = tempfile.mkstemp(suffix=".jsonl")
    with os.fdopen(fd, "w") as f:
        for d in docs:
            f.write(json.dumps(d) + "\n")
    return load_strandset_jsonl(path, enc)


def _docs(held_codes):
    docs = [dict(kind="doc", split="train", sha256="t0",
                 code="fn train() { let x = 1; }" * 20)]
    for i, code in enumerate(held_codes):
        docs.append(dict(kind="doc", split="held", sha256=f"h{i}",
                         code=code))
    return docs


def uniform_forward(p, cfg, idx):
    return np.zeros((1, idx.shape[1], cfg["vocab"])), None


def test_windows_never_cross_docs_and_cap():
    strand = _strand(_docs(["a" * 300, "b" * 10, "c"]))
    wins = held_windows(strand, window=128, cap_tokens=30000)
    assert [len(w) for _, w in wins] == [128, 128, 44, 10, 1]
    assert [di for di, _ in wins] == [0, 0, 0, 1, 2]
    assert not any((w == DOC_SEP).any() for _, w in wins)
    capped = held_windows(strand, window=128, cap_tokens=200)
    assert sum(len(w) for _, w in capped) == 200
    # StrandData method agrees
    assert [len(w) for _, w in strand.held_windows(128, 200)] == \
        [len(w) for _, w in capped]


def test_bpc_math_uniform_and_skips():
    strand = _strand(_docs(["fn held() { let y = 1; }" * 4]))
    out = eval_strand_held({}, FakeBPE(), strand, CFG,
                           uniform_forward)
    doc = strand.held_docs_tokens[0]
    targets = doc[1:]
    chars = sum(1 + int(t) % 3 for t in targets)
    assert out["eval_tokens"] == len(targets)
    assert out["eval_chars"] == chars
    assert abs(out["nll_per_token"] - math.log(771)) < 1e-3
    assert abs(out["bits_per_char"]
               - math.log2(771) * len(targets) / chars) < 1e-3
    assert out["bits_per_char"] == out["uniform_bits_per_char"]
    assert out["held_docs_scored"] == 1
    assert out["never_trained_on"] is True
    json.dumps(out)  # receipt-ready


def test_empty_and_short_held_is_none_not_zero():
    strand = _strand(_docs(["x"]))          # 1 held token
    out = eval_strand_held({}, FakeBPE(), strand, CFG,
                           uniform_forward)
    assert out["bits_per_char"] is None and "reason" in out
    strand = _strand(_docs([]))             # no held docs at all
    out = eval_strand_held({}, FakeBPE(), strand, CFG,
                           uniform_forward)
    assert out["bits_per_char"] is None
    assert out["held_docs"] == 0 and out["eval_tokens"] == 0


def test_truncation_reported():
    strand = _strand(_docs(["a" * 500, "b" * 500]))
    out = eval_strand_held({}, FakeBPE(), strand, CFG,
                           uniform_forward, cap_tokens=300)
    assert out["truncated"] is True
    assert out["held_tokens_total"] == 1000
    assert out["held_tokens_considered"] == 300
    assert out["held_docs_scored"] == 1     # second doc past cap


def test_real_sample100_tiny_held_scores():
    # the case eval_bpc(ctx=256) cannot score: 116 stream tokens
    from model2 import forward, init_params
    from train_rust import CFG as REAL_CFG, FimBPE
    merges = [tuple(m) for m in
              json.load(open("tokenizer/rust_bpe768.json"))["merges"]]
    bpe = FimBPE(merges)
    strand = load_strandset_jsonl(
        "phase2_data/strandset_sample100.jsonl", bpe.encode)
    assert strand.stats["held_docs"] == 2
    p = {k: x.astype(np.float32) for k, x in
         init_params(REAL_CFG, np.random.default_rng(0)).items()}
    out = eval_strand_held(p, bpe, strand, REAL_CFG, forward)
    print("sample100 held (init params)", out)
    assert out["bits_per_char"] is not None
    assert math.isfinite(out["bits_per_char"])
    # untrained model: near uniform, sanity band not quality claim
    assert abs(out["bits_per_char"]
               - out["uniform_bits_per_char"]) < 1.5
    assert out["held_docs_scored"] == 2
    assert out["eval_tokens"] == \
        sum(len(d) - 1 for d in strand.held_docs_tokens)
    assert out["skipped_special_targets"] == 0


def test_receipt_wiring_present():
    # both receipt paths carry the block; train_rust keeps it out
    # of overall_held by construction (separate variable)
    dry = open("phase2_train.py").read()
    full = open("train_rust.py").read()
    assert "strandset_held_eval=held_eval" in dry
    assert "strandset_held_eval=strand_held" in full
    assert "strand_held = None" in full
    held_block = full.split("held_evs =")[0].rsplit(
        "strand_held = None", 1)[1]
    assert "evals[" not in held_block  # never folded into evals


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
