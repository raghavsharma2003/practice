"""Self-contained GPT-2 byte-level BPE tokenizer (no network, reads vocab.json + merges.txt)."""
import json
from functools import lru_cache

import regex as re


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


class GPT2BPE:
    def __init__(self, path):
        self.enc = json.load(open(f"{path}/vocab.json", encoding="utf-8"))
        self.dec = {v: k for k, v in self.enc.items()}
        merges = open(f"{path}/merges.txt", encoding="utf-8").read().split("\n")[1:-1]
        self.rank = {tuple(m.split()): i for i, m in enumerate(merges)}
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.pat = re.compile(r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")
        self._bpe = lru_cache(maxsize=100000)(self._bpe_uncached)

    def _bpe_uncached(self, token):
        word = tuple(token)
        while len(word) > 1:
            pairs = {(a, b) for a, b in zip(word, word[1:])}
            best = min(pairs, key=lambda p: self.rank.get(p, float("inf")))
            if best not in self.rank:
                break
            a, b = best
            new, i = [], 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = tuple(new)
        return word

    def encode(self, text):
        ids = []
        for tok in self.pat.findall(text):
            tok = "".join(self.b2u[b] for b in tok.encode("utf-8"))
            ids.extend(self.enc[t] for t in self._bpe(tok))
        return ids

    def decode(self, ids):
        text = "".join(self.dec[int(i)] for i in ids)
        return bytes(self.u2b[c] for c in text).decode("utf-8", errors="replace")
