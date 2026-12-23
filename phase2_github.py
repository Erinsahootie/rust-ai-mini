#!/usr/bin/env python3
"""Build phase2 GitHub Rust slice from cloned permissive repos.

Deterministic (sorted repo/dir/file walk), dedupe exact vs
phase1 manifest + within, chunk large files, and apply the
per-repo TRAIN cap in-builder: at most TRAIN_CAP_CHARS of
train chars per repo, greedy-fit in walk order (a train doc
that would cross the cap is skipped, later smaller docs may
still fit). Held docs (hash split, 1-in-20 files) are always
kept and never count toward the cap, so the held set is the
same with or without capping; a capped-out train doc does
not claim its sha, so it cannot block a held duplicate.
Without the cap wgpu alone was 12.3M of 35M chars; capped,
the slice is ~3.2k docs / ~19.7M chars and no repo dominates.

Input:  phase2_data/github_repos/<repo>/ shallow clones
        (phase2_github_aio.sh fetches them on the AIO).
Output: phase2_data/github_rust.jsonl (gitignored) +
        phase2_github_receipt.json.
"""
import hashlib, json, os, re
from collections import Counter
ROOT=os.path.join(os.path.dirname(__file__),'phase2_data/github_repos')
OUT=os.path.join(os.path.dirname(__file__),'phase2_data/github_rust.jsonl')
MAN=os.path.join(os.path.dirname(__file__),'corpus_manifest.json')
RECEIPT=os.path.join(os.path.dirname(__file__),'phase2_github_receipt.json')
TRAIN_CAP_CHARS=2_500_000
LICENSE={'serde':'MIT OR Apache-2.0','anyhow':'MIT OR Apache-2.0','thiserror':'MIT OR Apache-2.0','clap':'MIT OR Apache-2.0','ripgrep':'Unlicense OR MIT','fd':'MIT OR Apache-2.0','bat':'MIT OR Apache-2.0','hyperfine':'MIT OR Apache-2.0','rand':'MIT OR Apache-2.0','image':'MIT OR Apache-2.0','egui':'MIT OR Apache-2.0','wgpu':'MIT OR Apache-2.0','tokio':'MIT','hyper':'MIT','reqwest':'MIT OR Apache-2.0','regex':'MIT OR Apache-2.0'}
EXCL={'.git','target','tests','test','fixtures','examples','benches','fuzz','vendor','third-party'}
def norm(s): return re.sub(r'\s+',' ',s).strip()
def chunks(text):
    if len(text)<=9000: yield text; return
    parts=re.split(r'\n(?=(?:pub\s+)?(?:fn|struct|enum|impl|trait|mod)\b)',text)
    cur=''
    for p in parts:
        if len(cur)+len(p)>9000 and cur: yield cur; cur=p
        else: cur+=('\n' if cur else '')+p
        while len(cur)>12000: yield cur[:9000]; cur=cur[9000:]
    if cur: yield cur
def main():
    existing={f['sha256'] for f in json.load(open(MAN))['files']}
    seen=set(); docs=[]; stats=Counter(); per={}
    for repo in sorted(LICENSE):
        base=os.path.join(ROOT,repo)
        if not os.path.isdir(base):
            raise SystemExit(f'missing clone {base} '
                             '(run phase2_github_aio.sh first)')
        c=Counter()
        for dp,dns,fns in os.walk(base):
            dns[:]=sorted(d for d in dns if d not in EXCL)
            for fn in sorted(fns):
                if not fn.endswith('.rs'): continue
                path=os.path.join(dp,fn); rel=os.path.relpath(path,base)
                try: text=open(path,encoding='utf-8').read()
                except Exception: stats['unreadable']+=1; continue
                if len(text)<200: stats['too_small']+=1; continue
                if sum(ord(ch)>127 for ch in text)/max(len(text),1)>0.02: stats['nonascii']+=1; continue
                fh=hashlib.sha256(text.encode()).hexdigest()
                if fh in existing: stats['dup_phase1']+=1; continue
                split='held' if int(hashlib.sha256((repo+'/'+rel).encode()).hexdigest()[:8],16)%20==0 else 'train'
                for i,ch in enumerate(chunks(text)):
                    if len(ch)<200: continue
                    sha=hashlib.sha256(norm(ch).encode()).hexdigest()
                    if sha in seen: stats['dup_within']+=1; continue
                    if split=='train' and c['train_chars']+len(ch)>TRAIN_CAP_CHARS:
                        # cap: skip, do not claim sha, keep
                        # scanning for smaller docs that fit
                        stats['capped_docs']+=1; stats['capped_chars']+=len(ch)
                        c['capped_docs']+=1; c['capped_chars']+=len(ch)
                        continue
                    seen.add(sha)
                    docs.append(dict(category='github_rust',crate=repo,source=f'{repo}/{rel}#{i}',kind='doc',code=ch,chars=len(ch),est_tokens=round(len(ch)/2.224),sha256=sha,tier='B',tier_reason='real_repo_uncompiled',split=split,license=LICENSE[repo]))
                    c[split+'_docs']+=1; c[split+'_chars']+=len(ch)
        per[repo]=dict(c,license=LICENSE[repo])
    os.makedirs(os.path.dirname(OUT),exist_ok=True)
    with open(OUT,'w') as f:
        for d in docs: f.write(json.dumps(d)+'\n')
    receipt=dict(train_cap_chars_per_repo=TRAIN_CAP_CHARS,repos=per,docs=len(docs),train_docs=sum(d['split']=='train' for d in docs),held_docs=sum(d['split']=='held' for d in docs),chars=sum(d['chars'] for d in docs),train_chars=sum(d['chars'] for d in docs if d['split']=='train'),held_chars=sum(d['chars'] for d in docs if d['split']=='held'),est_tokens=sum(d['est_tokens'] for d in docs),stats=dict(stats),out=OUT)
    json.dump(receipt,open(RECEIPT,'w'),indent=1)
    print(json.dumps(receipt,indent=1))
if __name__=='__main__': main()
