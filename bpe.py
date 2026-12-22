"""Tiny BPE tokenizer (word-chunk pre-tokenized, merges within chunks).
Base alphabet = printable ASCII + newline + \\x00 doc-separator.
Merges never cross chunk boundaries (whitespace runs are own chunks),
which keeps encoding fast and merges meaningful for code.
"""
import re, collections, json

CHUNK = re.compile(r"\s+|\S+")
BASE = [chr(i) for i in range(32, 127)] + ["\n", "\x00"]

def sanitize(t):
    return "".join(c if (32 <= ord(c) < 127 or c in "\n\x00") else " " for c in t).replace("\t", "  ")

class BPE:
    def __init__(self, merges=None):
        self.merges = [tuple(m) for m in (merges or [])]
        self.tokens = list(BASE)
        for a, b in self.merges:
            self.tokens.append(self.tokens[a] + self.tokens[b])
        self.rank = {m: i for i, m in enumerate(self.merges)}
        self.stoi = {c: i for i, c in enumerate(BASE)}

    @property
    def vocab(self): return len(self.tokens)

    def encode_chunk(self, chunk):
        ids = [self.stoi.get(c, self.stoi[" "]) for c in chunk]
        while len(ids) > 1:
            best, bi = None, -1
            for i in range(len(ids) - 1):
                r = self.rank.get((ids[i], ids[i + 1]))
                if r is not None and (best is None or r < best):
                    best, bi = r, i
            if bi < 0: break
            a, b = self.merges[best]
            ids = ids[:bi] + [len(BASE) + best] + ids[bi + 2:]
        return ids

    def encode(self, text):
        out = []
        for chunk in CHUNK.findall(sanitize(text)):
            out.extend(self.encode_chunk(chunk))
        return out

    def decode(self, ids):
        return "".join(self.tokens[i] for i in ids).replace("\x00", "\n")

    def save(self, path):
        json.dump({"merges": self.merges}, open(path, "w"))

    @staticmethod
    def load(path):
        return BPE(json.load(open(path))["merges"])

def train_bpe(text, vocab_size=512):
    """Learn merges on unique chunks weighted by frequency."""
    text = sanitize(text)
    freq = collections.Counter(CHUNK.findall(text))
    stoi = {c: i for i, c in enumerate(BASE)}
    words = {w: ([stoi.get(c, stoi[" "]) for c in w], n) for w, n in freq.items()}
    merges = []
    target = vocab_size - len(BASE)
    for step in range(target):
        pairs = collections.Counter()
        for ids, n in words.values():
            for i in range(len(ids) - 1):
                pairs[(ids[i], ids[i + 1])] += n
        if not pairs: break
        (a, b), cnt = pairs.most_common(1)[0]
        if cnt < 8: break
        new = len(BASE) + step
        merges.append((a, b))
        for w, (ids, n) in list(words.items()):
            if len(ids) < 2: continue
            out, i = [], 0
            while i < len(ids):
                if i < len(ids) - 1 and ids[i] == a and ids[i + 1] == b:
                    out.append(new); i += 2
                else:
                    out.append(ids[i]); i += 1
            words[w] = (out, n)
    return BPE(merges)
