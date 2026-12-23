# Phase2 GitHub Rust data (2026-12-22)
16 permissive repos cloned shallow: serde, anyhow, thiserror, clap, ripgrep (Unlicense/MIT), fd, bat, hyperfine, rand, image, egui, wgpu, tokio (MIT), hyper (MIT), reqwest, regex. Rest MIT OR Apache-2.0, license files verified.
Slice: phase2_data/github_rust.jsonl 3,241 docs, 19.7M chars, ~8.86M est tokens, per-repo train cap 2.5M chars, held 290 docs, dedupe vs phase1 manifest (0 dup) + within (2). phase2_data gitignored, not pushed.
Dry run 2 steps OK loss 6.66->6.62.
On AIO (after pulling phase2_github.py when pushed, or copy jsonl):
mkdir -p phase2_data/github_repos && cd phase2_data/github_repos
for r in serde-rs/serde dtolnay/anyhow dtolnay/thiserror clap-rs/clap BurntSushi/ripgrep sharkdp/fd sharkdp/bat sharkdp/hyperfine rust-random/rand image-rs/image emilk/egui gfx-rs/wgpu tokio-rs/tokio hyperium/hyper seanmonstar/reqwest rust-lang/regex; do git clone --depth 1 https://github.com/$r.git; done
cd ../.. && python3 phase2_github.py
Continue trained 24k model on phase2 mix 30% local/70% github, 2441 steps batch32 =10M positions (tagged outputs, no clobber):
python3 train_rust.py --phase2-jsonl phase2_data/github_rust.jsonl --local-share 0.3 --steps 2441 --batch 32 --seq 128 --workspace /media/infektedpc/1TB/Workspace --continue-from checkpoints/rust_phase1_progress.pkl
WARNING: without --continue-from this is a FRESH random-init run and overwrites weights_rust_phase1.bin at the end. Backup first: cp weights_rust_phase1.bin weights_rust_24000.bin
Note cap step in sandbox was post-process; uncapped builder gives 5,567 docs/15.7M tokens, wgpu-heavy. Prefer copy capped jsonl.
