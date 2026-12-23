"""phase2_github builder: per-repo train cap in-builder,
held exempt from the cap, deterministic output."""
import hashlib, json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
os.chdir(os.path.join(os.path.dirname(__file__), '..'))
import phase2_github as pg


def _held_name(repo):
    for i in range(1000):
        rel = f"held{i}.rs"
        h = hashlib.sha256((repo + "/" + rel).encode()).hexdigest()
        if int(h[:8], 16) % 20 == 0:
            return rel
    raise AssertionError("no held name found")


def _train_name(repo, i):
    while True:
        rel = f"train{i}.rs"
        h = hashlib.sha256((repo + "/" + rel).encode()).hexdigest()
        if int(h[:8], 16) % 20 != 0:
            return rel
        i += 1000


def test_cap_held_exempt_deterministic():
    with tempfile.TemporaryDirectory() as d:
        root = os.path.join(d, "repos")
        for repo in pg.LICENSE:
            os.makedirs(os.path.join(root, repo))
        # wgpu: 10 train files x ~3000 chars + 1 held ~3000;
        # cap 10000 -> train fills to <=10000, held kept whole
        # and does not eat cap room
        wgpu = os.path.join(root, "wgpu")
        for i in range(10):
            with open(os.path.join(wgpu, _train_name("wgpu", i)),
                      "w") as f:
                f.write(f"fn f{i}() {{}}\n" + "// x\n" * 600)
        with open(os.path.join(wgpu, _held_name("wgpu")), "w") as f:
            f.write("fn held() {}\n" + "// y\n" * 600)
        man = os.path.join(d, "manifest.json")
        json.dump(dict(files=[]), open(man, "w"))
        out = os.path.join(d, "out.jsonl")
        receipt_path = os.path.join(d, "receipt.json")
        saved = (pg.ROOT, pg.OUT, pg.MAN, pg.RECEIPT,
                 pg.TRAIN_CAP_CHARS)
        pg.ROOT, pg.OUT, pg.MAN, pg.RECEIPT, pg.TRAIN_CAP_CHARS = \
            root, out, man, receipt_path, 10000
        try:
            pg.main()
            first = open(out, "rb").read()
            pg.main()
            assert open(out, "rb").read() == first  # deterministic
        finally:
            (pg.ROOT, pg.OUT, pg.MAN, pg.RECEIPT,
             pg.TRAIN_CAP_CHARS) = saved
        docs = [json.loads(l) for l in first.decode().splitlines()]
        train = [x for x in docs if x["split"] == "train"]
        held = [x for x in docs if x["split"] == "held"]
        assert sum(x["chars"] for x in train) <= 10000
        assert len(train) == 3, len(train)  # 3 x ~3013 fit, 4th capped
        assert len(held) == 1 and held[0]["chars"] > 3000
        receipt = json.load(open(receipt_path))
        assert receipt["train_cap_chars_per_repo"] == 10000
        assert receipt["repos"]["wgpu"]["capped_docs"] == 7
        assert receipt["held_docs"] == 1


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
    print("ALL PASS")
