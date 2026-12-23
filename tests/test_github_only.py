"""github-only fresh arm: comment stripper + no-clobber
fresh-tag plan. Local only; nothing here trains."""
import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
import phase2_github as pg
import train_rust as tr


def test_strip_line_block_doc():
    src = ("//! inner\n/// doc\nfn f() { // trail\n"
           "    let x = 1; /* multi\nline /* nested */ end */\n"
           "    let y = 2;\n}\n")
    out = pg.strip_rust_comments(src)
    assert "inner" not in out and "doc" not in out
    assert "trail" not in out and "nested" not in out
    assert "let x = 1;" in out and "let y = 2;" in out


def test_strip_keeps_strings_chars_lifetimes():
    src = ('let s = "http://x /* y */";\n'
           "let r = r#\"a // b\"#;\n"
           "fn f<'a>(x: &'a str) -> char { '/' }\n"
           "let q = '\\''; let b = b'x';\n")
    out = pg.strip_rust_comments(src)
    assert '"http://x /* y */"' in out
    assert 'r#"a // b"#' in out
    assert "&'a str" in out and "'/'" in out
    assert "'\\''" in out and "b'x'" in out
    # hash-less raw string ending in backslash: the closing
    # quote is real, the comment after it must still strip
    out = pg.strip_rust_comments('let p = r"\\"; // gone\n')
    assert 'r"\\"' in out and "gone" not in out


def test_strip_doc_attr_and_token_fusion():
    out = pg.strip_rust_comments(
        '#[doc = "hello // world"]\npub fn f() {}\n'
        'let a = 1;/*x*/let b = 2;\n')
    assert "hello" not in out and "pub fn f() {}" in out
    assert "1;     let b" in out  # spaces, tokens never fuse


def test_plan_fresh_tagged_namespace():
    plan = tr.plan_fresh("github_only_nocomments",
                         phase2_jsonl="phase2_data/x.jsonl")
    assert plan["weights"] == \
        "weights_rust_github_only_nocomments.bin"
    assert plan["receipt"] == \
        "rust_github_only_nocomments_receipt.json"
    assert plan["progress"] == \
        "checkpoints/github_only_nocomments_progress.pkl"
    assert plan["npz"] == \
        "checkpoints/rust_github_only_nocomments.npz"
    assert tr.resolve_progress_path(plan, "x") == plan["progress"]


def test_plan_fresh_refuses_protected():
    for kw in (dict(weights="weights_rust_phase1.bin"),
               dict(receipt="rust_phase1_receipt.json"),
               dict(progress="checkpoints/rust_phase1_progress.pkl"),
               dict(progress="checkpoints/phase2_progress.pkl"),
               dict(npz="checkpoints/rust_phase1.npz"),
               dict(weights="same.bin", receipt="same.bin")):
        try:
            tr.plan_fresh("github_only_nocomments", **kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted protected {kw}")
    for bad in ("", "Phase1", "a/b", "x" * 42):
        try:
            tr.plan_fresh(bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"accepted bad tag {bad!r}")


def test_fresh_existing_outputs_refuse():
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "w.bin")
        open(w, "w").write("x")
        plan = tr.plan_fresh(
            "github_only_nocomments", weights=w,
            receipt=os.path.join(d, "r.json"),
            progress=os.path.join(d, "p.pkl"),
            npz=os.path.join(d, "n.npz"))
        try:
            tr.check_continuation_outputs(plan, resume=False)
        except ValueError:
            pass
        else:
            raise AssertionError("fresh clobber not refused")
        # resume without progress also refuses
        try:
            tr.check_continuation_outputs(plan, resume=True)
        except ValueError:
            pass
        else:
            raise AssertionError("resume-without-progress accepted")


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
