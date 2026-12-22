import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from phase2_strandset import (budget, compile_tier, extract_row,
                              run_pipeline, split_for, strip_fences,
                              synthetic_fixture)


def test_fixture_pipeline_counts():
    rows = synthetic_fixture()
    kept, rejects = run_pipeline(rows, compile_limit=10)
    # kept: clamp doc, FIM triple, serde (tier B), ringbuf
    assert len(kept) == 4, (kept, rejects)
    assert rejects["exact_dup"] == 1
    assert rejects["near_dup"] == 1
    assert rejects["no_code_field"] == 1  # summary-only, no input code
    assert rejects["placeholder"] == 1
    assert rejects["too_short"] == 1
    assert rejects["not_rust"] == 1
    fim = [d for d in kept if d["kind"] == "fim"]
    assert len(fim) == 1
    assert "for x in xs" in fim[0]["middle"]
    assert fim[0]["prefix"].endswith("let mut t = 0;")
    # no prose/instruction text leaks into kept docs
    blob = json.dumps(kept)
    assert "write clamp" not in blob and "ship it" not in blob
    assert "_code_for_dedupe" not in blob


def test_extract_fences_and_completion():
    assert strip_fences("```rust\nfn a() {}\n```") == "fn a() {}"
    doc, reason = extract_row(dict(
        crate_name="c", task_category="code_completion",
        input_data=json.dumps({"prefix": "// bump the counter by one\n"
                               "pub fn bump_counter_value"
                               "(x: i64) -> i64 {\n    let next = "}),
        output_data=json.dumps({"completion": "x + 1;\n    next\n}\n"})))
    assert reason is None and doc["kind"] == "fim" and doc["suffix"] == ""


def test_compile_tier_honest_without_rustc():
    tier, why = compile_tier("pub fn f() -> i64 { 1 }\n" * 3,
                             rustc="/nonexistent/rustc")
    # explicit bogus rustc path: subprocess would fail; guard is which()
    # in real calls -- here external/fragment paths must not claim A
    tier2, why2 = compile_tier("use serde::Serialize;\npub struct S;\n")
    assert (tier2, why2[0]) == ("B", "e")
    tier3, why3 = compile_tier("let x = compute_value(input);\n")
    assert (tier3, why3) == ("B", "fragment")


def test_split_deterministic_and_mostly_train():
    assert split_for("clampy") == split_for("clampy")
    splits = [split_for(f"crate{i}") for i in range(2000)]
    held = splits.count("held") / len(splits)
    assert 0.02 < held < 0.09, held


def test_blocklist_contamination():
    rows = synthetic_fixture()[:1]
    doc, _ = extract_row(rows[0])
    kept, rejects = run_pipeline(rows, blocklist_hashes=[doc["sha256"]])
    assert kept == [] and rejects["local_contamination"] == 1


def test_budget_math():
    kept, _ = run_pipeline(synthetic_fixture())
    b = budget(kept, 10)
    assert b["target"]["public_tokens"] == 14_000_000
    assert b["train_steps"]["batch32_seq128"] == 4882
    assert b["target"]["strandset_rows_to_scan_est"] <= 191_008
    assert b["aio_hours_est"]["fast_shape"] < b["aio_hours_est"]["old_shape"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
