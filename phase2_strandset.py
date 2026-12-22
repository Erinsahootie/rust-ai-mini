"""rust-ai-mini phase-2 prep: Strandset-Rust-v1 extract/FIM pipeline.

Local-only dry-run machinery (2026-12-22). Nothing here trains and
nothing downloads big: --fetch N pulls at most N rows through the HF
datasets-server rows API (no token, dataset is Apache-2.0, train
parquet is 103.8MB and is never pulled whole); --dry-run uses a
built-in synthetic fixture shaped like the real rows
(crate_name / input_data / output_data JSON strings / task_category,
per the Strand technical report) so the pipeline is testable offline.

Pipeline per row:
  extract  code/FIM only -- instruction/prose fields are dropped.
           Categories whose output is prose (review/summary/docstring/
           naming/search/bug report) are rejected by category, code
           categories still have to yield a code-looking field.
  clean    strip markdown fences, length/placeholder/non-ASCII gates.
  dedupe   exact (normalised sha256) + near-dup (word 8-gram shingle
           Jaccard >= 0.85 via inverted index) + optional local-corpus
           hash set (contamination vs held/probe hashes).
  verify   compile tier, never a false claim:
             A = rustc --crate-type lib passed (standalone, std only)
             B = unverified (fragment, external crate, or no rustc)
             R = standalone snippet rustc rejected -> dropped
           Sandbox has no rustc, so dry-run tiers are B; on Joel's box
           rustc exists and --compile-limit caps how many are checked
           (verify a stratified sample, estimate the rate -- checking
           30k snippets at ~0.2-1s each is hours, see PHASE2.md).
  split    deterministic by crate_name hash (crate-disjoint-ish):
           ~5% of crates -> held, rest train. Their test split is a
           held-out benchmark; never train on it, fetch train only.
  emit     JSONL docs {code|prefix/suffix/middle, category, crate,
           tier, split, sha256, chars, est_tokens} + receipt JSON.

FIM: rows carrying prefix/suffix/middle (or prefix+completion) keep
the triple; plain docs get FIM synthesised at batch time by the
existing train_rust.fim_sequence slicing, exactly like phase 1.
"""
import argparse, ast, hashlib, json, os, re, shutil, subprocess, sys
import tempfile, time, urllib.parse, urllib.request
from collections import Counter, defaultdict

DATASET = "Fortytwo-Network/Strandset-Rust-v1"
ROWS_API = "https://datasets-server.huggingface.co/rows"
FERTILITY = 2.224          # held chars/token, phase-1 receipt
# Real category names verified on a 100-row fetch 2026-12-22:
# code_generation/code_refactoring/code_optimization/code_review/
# bug_detection/comment_generation carry code in output_data
# (code/code_after/fixed_code/commented_code); docstring_generation/
# code_summarization/function_naming/variable_naming carry prose out
# but real code in input_data["code"] -- extracted as input_code.
# code_context is deliberately never extracted (surrounding-file
# duplication across rows; dedupe would mostly kill it anyway).
CODE_CATEGORIES = {
    "code_generation", "code_completion", "code_refactoring",
    "code_optimization", "code_review", "bug_detection",
    "comment_generation", "refactoring", "optimization",
    "test_generation", "api_usage_prediction",
    "fill_in_the_middle", "fim", "completion",
}
INPUT_CODE_CATEGORIES = {
    "docstring_generation", "code_summarization", "function_naming",
    "variable_naming", "summarization", "naming",
    "code_explanation",
}
PROSE_CATEGORIES = {"search", "explanation", "documentation"}
CODE_KEYS = ("code", "code_after", "commented_code", "fixed_code",
             "solution", "implementation", "refactored_code",
             "optimized_code", "test_code", "tests", "completion",
             "middle", "answer_code", "output_code")
MIN_CHARS, MAX_CHARS = 80, 8000
NEAR_DUP_JACCARD = 0.85
HELD_CRATE_FRACTION = 0.05
STD_CRATES = {"std", "core", "alloc", "crate", "self", "super"}


def _maybe_json(v):
    # output_data is JSON; input_data is a Python-repr dict string
    # (verified on real rows) -- ast.literal_eval, never eval.
    if isinstance(v, str):
        for parse in (json.loads, ast.literal_eval):
            try:
                return parse(v)
            except (ValueError, TypeError, SyntaxError, MemoryError):
                pass
        return v
    return v


def _find(obj, keys):
    """First string value for any of keys, searching nested dicts."""
    if isinstance(obj, dict):
        for k in keys:
            if isinstance(obj.get(k), str) and obj[k].strip():
                return obj[k]
        for v in obj.values():
            hit = _find(v, keys)
            if hit:
                return hit
    elif isinstance(obj, list):
        for v in obj:
            hit = _find(v, keys)
            if hit:
                return hit
    return None


def strip_fences(text):
    text = text.strip()
    m = re.match(r"```(?:rust|rs)?\n(.*?)```\s*$", text, re.S)
    if m:
        return m.group(1).strip("\n")
    # code embedded after prose: take the largest fenced block
    blocks = re.findall(r"```(?:rust|rs)?\n(.*?)```", text, re.S)
    if blocks:
        return max(blocks, key=len).strip("\n")
    return text


def looks_like_rust(code):
    return bool(re.search(
        r"\b(fn|struct|impl|enum|trait|mod|const|static|type|use|let|"
        r"pub|match|for|while|loop|return)\b", code)) and \
        ("{" in code or ";" in code)


def extract_row(row):
    """-> (doc dict, None) or (None, reject_reason)."""
    cat = str(row.get("task_category") or "").strip().lower()
    if cat in PROSE_CATEGORIES:
        return None, "prose_category"
    inp = _maybe_json(row.get("input_data"))
    out = _maybe_json(row.get("output_data"))
    # FIM triple, wherever it hides
    pre = _find(inp, ("prefix", "pre")) or _find(out, ("prefix", "pre"))
    suf = _find(inp, ("suffix", "suf")) or _find(out, ("suffix", "suf"))
    mid = _find(out, ("middle", "mid", "completion"))
    doc = {"category": cat or "unknown",
           "crate": str(row.get("crate_name") or "unknown")}
    if pre and suf is not None and mid:
        doc.update(kind="fim", prefix=strip_fences(pre),
                   suffix=strip_fences(suf), middle=strip_fences(mid))
        code = doc["prefix"] + doc["middle"] + doc["suffix"]
    elif pre and mid:  # completion: prefix in, completion out
        doc.update(kind="fim", prefix=strip_fences(pre), suffix="",
                   middle=strip_fences(mid))
        code = doc["prefix"] + doc["middle"]
    else:
        code = None
        if cat in INPUT_CODE_CATEGORIES:
            code = _find(inp, ("code",))
            doc["source"] = "input_code"
        if not code:
            code = _find(out, CODE_KEYS)
            doc.setdefault("source", "output_code")
        if code is None and isinstance(out, str):
            code = out
        if not code:
            return None, "no_code_field"
        code = strip_fences(code)
        doc.update(kind="doc", code=code)
    if cat and cat not in CODE_CATEGORIES and doc["kind"] == "doc" \
            and not looks_like_rust(code):
        return None, "unknown_category_not_code"
    if not looks_like_rust(code):
        return None, "not_rust"
    if len(code) < MIN_CHARS:
        return None, "too_short"
    if len(code) > MAX_CHARS:
        return None, "too_long"
    if "todo!()" in code or "unimplemented!()" in code:
        return None, "placeholder"
    if sum(ord(c) > 127 for c in code) / max(len(code), 1) > 0.02:
        return None, "non_ascii"
    doc["chars"] = len(code)
    doc["est_tokens"] = round(len(code) / FERTILITY)
    doc["sha256"] = hashlib.sha256(
        re.sub(r"\s+", " ", code).strip().encode()).hexdigest()
    doc["_code_for_dedupe"] = code
    return doc, None


RUST_KEYWORDS = {
    "fn", "let", "mut", "pub", "struct", "impl", "enum", "trait", "mod",
    "const", "static", "type", "use", "match", "for", "while", "loop",
    "return", "if", "else", "in", "ref", "move", "where", "dyn", "async",
    "await", "unsafe", "crate", "self", "Self", "super", "true", "false",
    "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64",
    "u128", "usize", "f32", "f64", "bool", "char", "str",
}


def shingles(code, n=8):
    # identifier/number-normalised: a renamed template is a near-dup
    raw = re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", code)
    words = [w if w in RUST_KEYWORDS or not (w[0].isalpha() or w[0] == "_")
             else "ID" for w in raw]
    words = ["NUM" if w.isdigit() else w for w in words]
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


class Deduper:
    """Exact + near-dup (shingle Jaccard) + external hash blocklist."""

    def __init__(self, blocklist_hashes=()):
        self.seen_hashes = set(blocklist_hashes)
        self.blocklist = set(blocklist_hashes)
        self.index = defaultdict(list)   # shingle -> [doc_id]
        self.shingle_sets = []

    def check(self, doc):
        """-> None if kept (and registers it), else reject reason."""
        if doc["sha256"] in self.blocklist:
            return "local_contamination"
        if doc["sha256"] in self.seen_hashes:
            return "exact_dup"
        sh = shingles(doc["_code_for_dedupe"])
        cand = Counter()
        for s in sh:
            for did in self.index.get(s, ()):
                cand[did] += 1
        for did, shared in cand.most_common(20):
            other = self.shingle_sets[did]
            jac = shared / max(len(sh | other), 1)
            if jac >= NEAR_DUP_JACCARD:
                return "near_dup"
        did = len(self.shingle_sets)
        self.shingle_sets.append(sh)
        for s in sh:
            self.index[s].append(did)
        self.seen_hashes.add(doc["sha256"])
        return None


def external_crates(code):
    roots = set(re.findall(r"^\s*use\s+([A-Za-z_][A-Za-z0-9_]*)", code, re.M))
    roots |= set(re.findall(r"\bextern\s+crate\s+([A-Za-z_]\w*)", code))
    return roots - STD_CRATES


def compile_tier(code, rustc=None, timeout=5):
    """A pass / B unverified / R standalone-but-rejected. Honest tiers."""
    if external_crates(code):
        return "B", "external_crate:" + ",".join(sorted(external_crates(code)))
    if not re.search(r"\b(fn|struct|impl|enum|trait|mod|const|static|"
                     r"type)\b", code):
        return "B", "fragment"
    rustc = rustc or shutil.which("rustc")
    if not rustc or not os.path.exists(rustc):
        return "B", "no_rustc"
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "snippet.rs")
        open(src, "w").write(code)
        try:
            r = subprocess.run(
                [rustc, "--edition=2021", "--crate-type", "lib",
                 "--emit=metadata", "-o", os.path.join(td, "s.rmeta"), src],
                capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return "B", "rustc_timeout"
    return ("A", "rustc_ok") if r.returncode == 0 else ("R", "rustc_fail")


def split_for(crate):
    h = int(hashlib.sha256(crate.encode()).hexdigest()[:8], 16)
    return "held" if h / 0xFFFFFFFF < HELD_CRATE_FRACTION else "train"


def run_pipeline(rows, blocklist_hashes=(), compile_limit=0, rustc=None):
    deduper = Deduper(blocklist_hashes)
    kept, rejects = [], Counter()
    compiled = 0
    for row in rows:
        doc, reason = extract_row(row)
        if doc is None:
            rejects[reason] += 1
            continue
        reason = deduper.check(doc)
        if reason:
            rejects[reason] += 1
            continue
        if compiled < compile_limit:
            tier, why = compile_tier(doc.pop("_code_for_dedupe"),
                                     rustc=rustc)
            compiled += 1
        else:
            tier, why = "B", "compile_not_sampled"
            doc.pop("_code_for_dedupe")
        if tier == "R":
            rejects["rustc_fail"] += 1
            continue
        doc["tier"], doc["tier_reason"] = tier, why
        doc["split"] = split_for(doc["crate"])
        kept.append(doc)
    return kept, rejects


def budget(kept, rows_in):
    """Measured sample -> phase-2 projection (assumptions labelled)."""
    chars = sum(d["chars"] for d in kept)
    toks = sum(d["est_tokens"] for d in kept)
    keep_rate = len(kept) / max(rows_in, 1)
    avg_tok = toks / max(len(kept), 1)
    # target mix (README): ~20M token positions, 30% local / 70% public
    public_tokens_target = 14_000_000
    docs_needed = int(public_tokens_target / max(avg_tok, 1))
    rows_needed = int(docs_needed / max(keep_rate, 1e-9))
    return dict(
        sample_rows=rows_in, kept=len(kept),
        keep_rate=round(keep_rate, 3), sample_chars=chars,
        sample_est_tokens=toks, avg_est_tokens_per_doc=round(avg_tok, 1),
        target=dict(total_positions=20_000_000, local_share=0.30,
                    public_tokens=public_tokens_target,
                    public_docs_needed_est=docs_needed,
                    strandset_rows_to_scan_est=min(rows_needed, 191_008),
                    strandset_total_rows=191_008),
        train_steps=dict(batch32_seq128=int(20_000_000 / (32 * 128)),
                         batch8_seq128=int(20_000_000 / (8 * 128))),
        aio_hours_est=dict(
            basis="3000 steps batch8 in 29min on AIO = 1765 tok/s; "
                  "fast-trainer +32% tok/s sandbox smoke, unproven AIO",
            old_shape=round(20_000_000 / 1765 / 3600, 2),
            fast_shape=round(20_000_000 / (1765 * 1.32) / 3600, 2)),
        compile_verify=dict(
            basis="rustc ~0.2-1s/snippet; verify stratified sample, "
                  "estimate rate, do not check every doc",
            sample_2000_minutes=[round(2000 * 0.2 / 60, 1),
                                 round(2000 * 1.0 / 60, 1)],
            all_docs_needed_hours=[round(docs_needed * 0.2 / 3600, 1),
                                   round(docs_needed * 1.0 / 3600, 1)]),
        caveat="avg doc size/keep-rate from this sample only; "
               "re-measure on a 2k-row fetch before committing")


def fetch_rows(n, offset=0, split="train"):
    """At most n rows via datasets-server; never the 103.8MB parquet."""
    assert split == "train", "test split is their benchmark, do not train"
    q = urllib.parse.urlencode(dict(dataset=DATASET, config="default",
                                    split=split, offset=offset,
                                    length=min(n, 100)))
    req = urllib.request.Request(ROWS_API + "?" + q,
                                 headers={"User-Agent": "rust-ai-mini-phase2"})
    with urllib.request.urlopen(req, timeout=30) as r:
        data = json.load(r)
    return [x["row"] for x in data.get("rows", [])][:n]


def synthetic_fixture():
    """Rows shaped like the real thing, incl. every reject path."""
    good = ("pub fn clamp_i64(x: i64, lo: i64, hi: i64) -> i64 {\n"
            "    if x < lo { return lo; }\n"
            "    if x > hi { return hi; }\n"
            "    x\n}\n"
            "pub fn clamp_all(xs: &mut [i64], lo: i64, hi: i64) {\n"
            "    for x in xs.iter_mut() { *x = clamp_i64(*x, lo, hi); }\n"
            "}\n")
    rows = [
        dict(crate_name="clampy", task_category="code_generation",
             input_data=json.dumps({"instruction": "write clamp"}),
             output_data=json.dumps({"code": "```rust\n" + good + "```"})),
        # exact dup of the above, different crate
        dict(crate_name="other", task_category="code_generation",
             input_data="{}", output_data=json.dumps({"code": good})),
        # near dup: one identifier renamed
        dict(crate_name="clampy", task_category="refactoring",
             input_data="{}",
             output_data=json.dumps(
                 {"refactored_code": good.replace("clamp_i64", "clamp_val")})),
        # FIM triple
        dict(crate_name="vecx", task_category="code_completion",
             input_data=json.dumps({
                 "prefix": "pub fn sum(xs: &[i32]) -> i32 {\n    let mut t = 0;\n",
                 "suffix": "\n    t\n}\n"}),
             output_data=json.dumps(
                 {"middle": "    for x in xs.iter() {\n"
                            "        t += *x;\n    }"})),
        # external crate -> tier B, kept
        dict(crate_name="serdey", task_category="code_generation",
             input_data="{}",
             output_data=json.dumps({"code":
                 "use serde::Serialize;\n"
                 "#[derive(Serialize)]\npub struct Point { pub x: i32, "
                 "pub y: i32 }\nimpl Point {\n    pub fn new(x: i32, "
                 "y: i32) -> Self { Self { x, y } }\n}\n"})),
        # prose category -> reject even though text mentions code
        dict(crate_name="clampy", task_category="code_summarization",
             input_data="{}",
             output_data=json.dumps({"summary": "fn clamp looks fine, "
                                              "ship it, nice bounds checks"})),
        # placeholder -> reject
        dict(crate_name="stubby", task_category="code_generation",
             input_data="{}",
             output_data=json.dumps({"code":
                 "pub fn parse(s: &str) -> i64 {\n    todo!()\n}\n"
                 "pub fn parse2(s: &str) -> i64 { parse(s) + 1 }\n"})),
        # too short / not rust
        dict(crate_name="tiny", task_category="code_generation",
             input_data="{}", output_data=json.dumps({"code": "let x = 1;"})),
        dict(crate_name="prosey", task_category="code_generation",
             input_data="{}",
             output_data=json.dumps({"code": "This function adds two "
                 "numbers together and returns the result to the caller "
                 "for further processing in the program flow."})),
        # standalone std-only, second kept doc (different crate)
        dict(crate_name="ringbuf", task_category="code_generation",
             input_data="{}",
             output_data=json.dumps({"code":
                 "pub struct Ring { buf: [u8; 8], head: usize }\n"
                 "impl Ring {\n    pub fn new() -> Self {\n"
                 "        Self { buf: [0; 8], head: 0 }\n    }\n"
                 "    pub fn push(&mut self, b: u8) {\n"
                 "        self.buf[self.head] = b;\n"
                 "        self.head = (self.head + 1) % 8;\n    }\n}\n"})),
    ]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic fixture, no network")
    ap.add_argument("--fetch", type=int, default=0,
                    help="fetch at most N train rows via rows API")
    ap.add_argument("--rows-json", help="local JSON list of rows")
    ap.add_argument("--compile-limit", type=int, default=0)
    ap.add_argument("--out", default="phase2_data/strandset_docs.jsonl")
    ap.add_argument("--receipt", default="phase2_dryrun_receipt.json")
    args = ap.parse_args()
    t0 = time.time()
    source = "synthetic_fixture"
    if args.fetch:
        rows, source = fetch_rows(args.fetch), f"rows_api:{args.fetch}"
    elif args.rows_json:
        rows, source = json.load(open(args.rows_json)), args.rows_json
    else:
        rows = synthetic_fixture()
    # contamination blocklist: local held/probe file hashes
    blocklist = []
    if os.path.exists("corpus_manifest.json"):
        man = json.load(open("corpus_manifest.json"))
        blocklist = [e["sha256"] for e in man["files"]
                     if e["split"] in ("held", "probe")]
    kept, rejects = run_pipeline(rows, blocklist,
                                 compile_limit=args.compile_limit)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for d in kept:
            f.write(json.dumps(d) + "\n")
    receipt = dict(
        source=source, dataset=DATASET, license="apache-2.0",
        rows_in=len(rows), kept=len(kept),
        rejects=dict(rejects),
        by_category=dict(Counter(d["category"] for d in kept)),
        by_kind=dict(Counter(d["kind"] for d in kept)),
        by_tier=dict(Counter(d["tier"] + ":" + d["tier_reason"]
                             for d in kept)),
        by_split=dict(Counter(d["split"] for d in kept)),
        blocklist_hashes=len(blocklist),
        rustc=shutil.which("rustc"),
        budget=budget(kept, len(rows)),
        out=args.out, seconds=round(time.time() - t0, 2),
        note="dry-run/prep only, no training, nothing pushed; "
             "tier B = unverified, never claimed compiled")
    json.dump(receipt, open(args.receipt, "w"), indent=1)
    print(json.dumps(receipt, indent=1))
    print("VERDICT phase2 dry-run kept", len(kept), "of", len(rows),
          "rejects", dict(rejects))


if __name__ == "__main__":
    main()
