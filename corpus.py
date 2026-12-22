"""Corpus manifest for rust-ai-mini phase 1 (local-only).

Reads canonical Rust repos in place (no copied sources), per
~/workspace/rust-ai-mini-scope/REPORT.md (2026-12-22): 665 unique
.rs files, 26.56M chars after exact-hash dedup. Duplicate worktrees
(pluto-dock, pluto-reconcile, risky-display-fix, scratch, ...) are
never scanned -- only the canonical roots below.

Split: held-out by file, stratified by repo (~5% of files for repos
with >=20 files, deterministic by path hash; tiny repos train-only),
plus RustV as a whole-repo generalisation probe (all RustV files
held out of phase-1 training). Never split within a file.

Pluto is 55% of chars; target sampling share is capped at 30%,
remaining share proportional to other repos' train chars.
"""
import hashlib, json, os

# Sandbox: ~/workspace with Joel repos under infektedpc/.
# Joel's box (AIO): repos under /media/infektedpc/1TB/Workspace/,
# either directly or under infektedpc/ -- both layouts auto-detected.
# Override with RUST_AI_MINI_WORKSPACE=/path/to/Workspace.
WORKSPACE = os.environ.get(
    "RUST_AI_MINI_WORKSPACE", os.path.expanduser("~/workspace"))
ROOT_CANDIDATES = [
    ("pluto", ["infektedpc/pluto", "pluto"]),
    ("rustos", ["infektedpc/rustos", "rustos"]),
    ("RustyIDE", ["infektedpc/RustyIDE", "RustyIDE"]),
    ("risky", ["infektedpc/risky-riscv-emulator",
               "risky-riscv-emulator", "risky"]),
    ("rustv", ["infektedpc/rustv", "rustv", "RustV"]),
    ("tok-ui", ["tok-ui"]),
    ("pluto-android", ["pluto-android"]),
    ("rustide", ["rustide"]),
]
ROOTS = [(repo, cands[0]) for repo, cands in ROOT_CANDIDATES]
# rustide is a tiny sandbox-only example repo (1 unique .rs); it does
# not exist on Joel's box, where RustyIDE is the real folder. Absence
# is expected there, so it never triggers the missing-repos warning.
OPTIONAL_REPOS = {"rustide"}


def resolve_roots(workspace=None):
    """repo -> existing relative root under workspace (or None)."""
    ws = workspace or WORKSPACE
    out = {}
    for repo, cands in ROOT_CANDIDATES:
        out[repo] = next(
            (c for c in cands if os.path.isdir(os.path.join(ws, c))),
            None)
    return out
EXCLUDE_DIRS = {"target", ".git", "node_modules", "vendor", "build",
                "dist", "third-party", "extern", "deps"}
PLUTO_SHARE_CAP = 0.30
PROBE_REPO = "rustv"


def scan(workspace=None):
    """All canonical .rs files, exact-hash deduped (first copy kept)."""
    ws = workspace or WORKSPACE
    entries, seen, dupes = [], {}, []
    roots = resolve_roots(ws)
    missing = [r for r, rel in roots.items()
               if rel is None and r not in OPTIONAL_REPOS]
    if missing:
        print(f"WARNING missing repos under {ws}: {missing} "
              f"(skipped; check folder names)", flush=True)
    claimed = {}  # realpath -> repo, so a symlink alias (e.g. a
    # rustide -> RustyIDE link) is not scanned a second time
    for repo, rel_root in roots.items():
        if rel_root is None:
            continue
        real = os.path.realpath(os.path.join(ws, rel_root))
        if real in claimed:
            print(f"note: {repo} ({rel_root}) is the same folder as "
                  f"{claimed[real]}; scanned once", flush=True)
            continue
        claimed[real] = repo
        root = os.path.join(ws, rel_root)
        paths = []
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = sorted(d for d in dirnames
                                 if d not in EXCLUDE_DIRS)
            for name in sorted(filenames):
                if name.endswith(".rs"):
                    paths.append(os.path.join(dirpath, name))
        for path in sorted(paths):
            raw = open(path, "rb").read()
            digest = hashlib.sha256(raw).hexdigest()
            rel = os.path.relpath(path, ws)
            if digest in seen:
                dupes.append(dict(repo=repo, path=rel,
                                  duplicate_of=seen[digest]))
                continue
            seen[digest] = rel
            text = raw.decode("utf-8", errors="replace")
            entries.append(dict(
                repo=repo, path=rel, sha256=digest,
                chars=len(text), lines=text.count("\n") + 1,
                test_tag=("test" in rel.lower())))
    return entries, dupes


def assign_splits(entries):
    """held ~5% by file per repo (>=20 files); rustv all probe."""
    by_repo = {}
    for e in entries:
        by_repo.setdefault(e["repo"], []).append(e)
    for repo, files in by_repo.items():
        if repo == PROBE_REPO:
            for e in files:
                e["split"] = "probe"
            continue
        if len(files) < 20:
            for e in files:
                e["split"] = "train"
            continue
        ranked = sorted(files, key=lambda e: hashlib.sha256(
            (repo + "/" + e["path"]).encode()).hexdigest())
        n_held = max(1, round(len(files) * 0.05))
        held = {id(e) for e in ranked[:n_held]}
        for e in files:
            e["split"] = "held" if id(e) in held else "train"
    return entries


def target_shares(entries):
    """Sampling shares over train chars, Pluto capped at 30%."""
    chars = {}
    for e in entries:
        if e["split"] == "train":
            chars[e["repo"]] = chars.get(e["repo"], 0) + e["chars"]
    total = sum(chars.values())
    natural = {k: v / total for k, v in chars.items()}
    if natural.get("pluto", 0) <= PLUTO_SHARE_CAP:
        return natural, chars
    rest = total - chars["pluto"]
    shares = {"pluto": PLUTO_SHARE_CAP}
    for repo, c in chars.items():
        if repo != "pluto":
            shares[repo] = (1 - PLUTO_SHARE_CAP) * c / rest
    return shares, chars


def build_manifest(path="corpus_manifest.json", workspace=None):
    ws = workspace or WORKSPACE
    entries, dupes = scan(ws)
    assign_splits(entries)
    shares, train_chars = target_shares(entries)
    summary = {}
    for e in entries:
        s = summary.setdefault(e["repo"], dict(
            files=0, chars=0, train_files=0, held_files=0,
            probe_files=0, train_chars=0, held_chars=0, probe_chars=0))
        s["files"] += 1
        s["chars"] += e["chars"]
        s[e["split"] + "_files"] += 1
        s[e["split"] + "_chars"] += e["chars"]
    manifest = dict(
        workspace=ws,
        roots=resolve_roots(ws),
        exclude_dirs=sorted(EXCLUDE_DIRS),
        unique_files=len(entries),
        total_chars=sum(e["chars"] for e in entries),
        duplicates_dropped=dupes,
        probe_repo=PROBE_REPO,
        pluto_share_cap=PLUTO_SHARE_CAP,
        target_shares={k: round(v, 4) for k, v in shares.items()},
        summary=summary,
        files=entries)
    json.dump(manifest, open(path, "w"), indent=1)
    return manifest


def load_texts(manifest, workspace=None):
    """repo -> {split: text joined with \\x00 doc separators}."""
    ws = workspace or manifest.get("workspace") or WORKSPACE
    out = {}
    for e in manifest["files"]:
        text = open(os.path.join(ws, e["path"]),
                    encoding="utf-8", errors="replace").read()
        bucket = out.setdefault(e["repo"], {})
        bucket[e["split"]] = bucket.get(e["split"], "") + "\x00" + text
    return out


if __name__ == "__main__":
    import sys
    ws = sys.argv[1] if len(sys.argv) > 1 else None
    m = build_manifest(workspace=ws)
    print("workspace", m["workspace"], "roots", m["roots"])
    print(f"unique files {m['unique_files']} chars {m['total_chars']} "
          f"dupes dropped {len(m['duplicates_dropped'])}")
    for repo, s in m["summary"].items():
        print(repo, s)
    print("target shares", m["target_shares"])
