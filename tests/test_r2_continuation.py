"""Round U: R2 continuation entry cannot clobber the 12k ckpt.

Plan/load/refusal tests + dry-run CLI + psm_control batch +
one synthetic 1-step train_arm smoke in a temp dir (no real
training, no real checkpoint touched; source hash asserted
unchanged). Default legacy/cycle7 paths unchanged.
"""
import hashlib, json, os, pickle, subprocess, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
from model2 import init_params
from train_rust import (CFG, PROGRESS, check_continuation_outputs,
                        load_continuation, make_batch,
                        plan_continuation, train_arm)
from phase2_sampler import row_kinds


def _source_pkl(dirpath, step=12000):
    p = {k: x.astype(np.float32) for k, x in
         init_params(CFG, np.random.default_rng(7)).items()}
    path = os.path.join(dirpath, "rust_phase1_progress.pkl")
    rng = np.random.default_rng(9)
    with open(path, "wb") as f:
        # moments omitted (load_continuation tolerates; keeps
        # the synthetic ckpt ~4MB, /tmp is small/shared)
        pickle.dump(dict(p=p, losses=[1.5] * 10, step=step,
                         rng_state=rng.bit_generator.state), f)
    return path


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def test_plan_defaults_and_refusals():
    with tempfile.TemporaryDirectory() as d:
        src = _source_pkl(d)
        plan = plan_continuation(src)
        assert plan["tag"] == "r2_cycle7"
        assert plan["progress"] == "checkpoints/r2_cycle7_progress.pkl"
        assert plan["weights"] == "weights_rust_r2_cycle7.bin"
        assert plan["receipt"] == "rust_r2_cycle7_receipt.json"
        assert plan["npz"] == "checkpoints/rust_r2_cycle7.npz"
        ctl = plan_continuation(src, row_mix="psm_control")
        assert ctl["tag"] == "r2_psm_control"
        assert ctl["progress"] != plan["progress"]
        bad = [
            dict(weights=src),                      # output == source
            dict(weights="weights_rust_phase1.bin"),  # protected name
            dict(progress=PROGRESS),                # 12k progress
            dict(receipt="rust_phase1_receipt.json"),
            dict(npz="checkpoints/rust_phase1.npz"),
            dict(progress="checkpoints/phase2_progress.pkl"),
            dict(weights="x.bin", receipt="x.bin"),  # duplicate
            dict(tag="../evil"), dict(tag=""),
            dict(row_mix="legacy"),
        ]
        for kw in bad:
            try:
                plan_continuation(src, **kw)
                raise AssertionError(f"{kw} accepted")
            except ValueError:
                pass
        # symlink onto the source is still the source
        link = os.path.join(d, "link.pkl")
        os.symlink(src, link)
        try:
            plan_continuation(src, progress=link)
            raise AssertionError("symlink-to-source accepted")
        except ValueError:
            pass


def test_existing_outputs_refuse_fresh_allow_resume():
    with tempfile.TemporaryDirectory() as d:
        src = _source_pkl(d)
        plan = plan_continuation(
            src, progress=os.path.join(d, "p.pkl"),
            weights=os.path.join(d, "w.bin"),
            receipt=os.path.join(d, "r.json"),
            npz=os.path.join(d, "n.npz"))
        assert check_continuation_outputs(plan) == []
        open(plan["weights"], "wb").write(b"x")
        try:
            check_continuation_outputs(plan)
            raise AssertionError("fresh clobber accepted")
        except ValueError:
            pass
        try:  # resume without progress = guessing, refuse
            check_continuation_outputs(plan, resume=True)
            raise AssertionError("resume-without-progress accepted")
        except ValueError:
            pass
        open(plan["progress"], "wb").write(b"x")
        assert set(check_continuation_outputs(plan, resume=True)) == {
            plan["weights"], plan["progress"]}


def test_load_validates_and_copies():
    with tempfile.TemporaryDirectory() as d:
        src = _source_pkl(d)
        before = _sha(src)
        st = load_continuation(src)
        assert st["base_step"] == 12000 and st["source_sha256"] == before
        assert sum(x.size for x in st["p"].values()) == 1024000
        st["p"]["tok_emb"][0, 0] += 1.0       # copy, not alias
        assert _sha(src) == before
        for mutate in ("missing", "shape", "nan", "step"):
            saved = pickle.load(open(src, "rb"))
            if mutate == "missing":
                del saved["p"]["tok_emb"]
            elif mutate == "shape":
                saved["p"]["tok_emb"] = saved["p"]["tok_emb"][:10]
            elif mutate == "nan":
                saved["p"]["tok_emb"] = saved["p"]["tok_emb"].copy()
                saved["p"]["tok_emb"][0, 0] = np.nan
            else:
                saved["step"] = 0
            bad = os.path.join(d, "bad.pkl")
            pickle.dump(saved, open(bad, "wb"))
            try:
                load_continuation(bad)
                raise AssertionError(f"{mutate} accepted")
            except ValueError:
                pass
        try:
            load_continuation(os.path.join(d, "nope.pkl"))
            raise AssertionError("missing source accepted")
        except ValueError:
            pass


def test_psm_control_batch_matched():
    assert row_kinds(8, "psm_control") == ["l2r"] * 4 + ["psm"] * 4
    rng0 = np.random.default_rng(3)
    arrays = {"a": {"train": rng0.integers(1, 90, 200000)}}
    idx, tgt, w = make_batch(arrays, ["a"], np.array([1.0]),
                             np.random.default_rng(4), 8, 256,
                             row_mix="psm_control")
    assert idx.shape == tgt.shape == w.shape == (8, 256)
    assert (w == 1.0).all()                    # loss everywhere
    rows = np.concatenate([idx, tgt[:, -1:]], axis=1)
    assert [int(r[0]) == 768 for r in rows] == [False] * 4 + [True] * 4


def test_train_arm_one_synthetic_step_no_clobber():
    with tempfile.TemporaryDirectory() as d:
        src = _source_pkl(d)
        before = _sha(src)
        st = load_continuation(src)
        rng0 = np.random.default_rng(3)
        arrays = {"a": {"train": rng0.integers(1, 90, 200000)}}
        prog = os.path.join(d, "r2_progress.pkl")
        p, losses, _secs, _sampling = train_arm(
            arrays, {"a": 1.0}, steps=1, batch=8, seq=128,
            log_every=1, ckpt_every=1, prefetch=0,
            progress_path=prog, row_mix="cycle7", init_state=st)
        assert len(losses) == 1 and np.isfinite(losses[0])
        saved = pickle.load(open(prog, "rb"))
        assert saved["step"] == 12001 and saved["base_step"] == 12000
        assert saved["local_step"] == 1
        assert _sha(src) == before             # source untouched
        assert not np.allclose(p["tok_emb"], st["p"]["tok_emb"])
        # continuation may never write phase-1 progress
        try:
            train_arm(arrays, {"a": 1.0}, steps=1, batch=8, seq=128,
                      prefetch=0, progress_path=PROGRESS,
                      row_mix="cycle7", init_state=st)
            raise AssertionError("phase-1 progress write accepted")
        except ValueError:
            pass
        # resume with wrong base refuses before training
        saved["base_step"] = 999
        pickle.dump(saved, open(prog, "wb"))
        try:
            train_arm(arrays, {"a": 1.0}, steps=2, batch=8, seq=128,
                      prefetch=0, progress_path=prog, resume=True,
                      row_mix="cycle7", init_state=st)
            raise AssertionError("wrong-base resume accepted")
        except ValueError:
            pass


def test_dry_run_cli_writes_nothing():
    with tempfile.TemporaryDirectory() as d:
        src = _source_pkl(d)
        before = _sha(src)
        script = os.path.join(os.getcwd(), "train_rust.py")
        out = subprocess.run(
            [sys.executable, script, "--continue-from", src,
             "--row-mix", "cycle7", "--steps", "600", "--seq", "256",
             "--dry-run"], cwd=d, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        assert "dry-run" in out.stdout and "12000" in out.stdout
        assert os.listdir(d) == ["rust_phase1_progress.pkl"]
        assert _sha(src) == before
        # protected output via CLI refuses, still writes nothing
        out = subprocess.run(
            [sys.executable, script, "--continue-from", src,
             "--row-mix", "psm_control", "--steps", "600",
             "--weights", "weights_rust_phase1.bin", "--dry-run"],
            cwd=d, capture_output=True, text=True)
        assert out.returncode != 0
        assert os.listdir(d) == ["rust_phase1_progress.pkl"]


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
