"""Pilot 0b: free-running ("spontaneous activity") readouts under perturbation.

Brain signal-diversity results under psychedelics (Schartner et al. 2017) are measured on spontaneous
activity. The transformer analogue is not teacher-forced reading (input-driven) but autoregressive
free-running generation from an empty prompt, where the model's own outputs are its only input.

Conditions are chosen to be dose-matched on the natural-text KL measured by run_pilot.py.
Readouts per condition (batch of unconditional samples, temperature 1):
  tok_lz        LZ76 complexity of the generated token stream / shuffled surrogate
  act_lz        LZ76 of median-binarised final-layer activity (48 fixed random projections) / shuffled
  step_entropy  mean next-token entropy during generation
  rep2          fraction of repeated bigrams (looping)
  base_nll      NLL of the generated text under the UNPERTURBED model (how far from the normal manifold)
  first_person  fraction of tokens that are first-person pronouns
"""
import json
import math
import sys
import time

import numpy as np
import torch

from bpe import GPT2BPE
from gpt2_min import GPT2Min, layer_dict
from run_measures import lz76

MODEL = sys.argv[1]
PILOT = json.load(open(sys.argv[2]))
OUT = sys.argv[3]
TARGET_KL = [float(x) for x in sys.argv[4].split(",")] if len(sys.argv) > 4 else [0.3, 1.0]
B, NEW = 8, 64

tok = GPT2BPE("/home/user/models/gpt2")
model = GPT2Min(f"/home/user/models/{MODEL}")
L = model.n_layer
bands = {"lower": list(range(0, L // 3)), "middle": list(range(L // 3, 2 * L // 3)),
         "upper": list(range(2 * L // 3, L)), "all": list(range(L))}
KEY = {"attn_sharp": "attn_temp", "mlp_gain_down": "mlp_gain"}
PROJ = torch.randn(model.d, 48, generator=torch.Generator().manual_seed(1)) / math.sqrt(model.d)
FP = {tok.encode(w)[0] for w in [" I", " me", " my", " myself", "I", " mine", " we", " our"]}


def pick_conditions():
    """For each family x band, the tested dose whose natural-text KL is closest (in log space) to each target."""
    out = []
    groups = {}
    for c in PILOT["conditions"]:
        groups.setdefault((c["family"], c["band"]), []).append(c)
    for (fam, band), cs in groups.items():
        for target in TARGET_KL:
            best = min(cs, key=lambda c: abs(math.log(max(c["kl"], 1e-4) / target)))
            if abs(math.log(max(best["kl"], 1e-4) / target)) < math.log(1.8):
                out.append((fam, band, best["dose"], best["kl"], target))
    return out


def lz_norm_bits(bits):
    s = "".join(map(str, bits))
    sh = "".join(map(str, np.random.RandomState(1).permutation(bits)))
    return lz76(s) / lz76(sh)


def token_lz(ids):
    """LZ76 over the token sequence (symbols = token ids) relative to a shuffled surrogate."""
    def lz_seq(seq):
        i, c, n = 0, 0, len(seq)
        seen = set()
        while i < n:
            k = 1
            while i + k <= n and tuple(seq[i:i + k]) in seen:
                k += 1
            for j in range(1, k + 1):
                seen.add(tuple(seq[i:i + j]))
            c += 1
            i += k
        return c
    seq = list(ids)
    sh = list(np.random.RandomState(1).permutation(seq))
    return lz_seq(seq) / lz_seq(sh)


@torch.no_grad()
def freerun(iv, seed):
    gen = torch.Generator().manual_seed(seed)
    ids = torch.full((B, 1), 50256)
    ents = []
    for _ in range(NEW):
        logits = model.forward(ids, iv, gen=gen)[:, -1]
        p = logits.softmax(-1)
        ents.append(float(-(p * p.clamp_min(1e-12).log()).sum(-1).mean()))
        nxt = torch.multinomial(p, 1, generator=gen)
        ids = torch.cat([ids, nxt], 1)
    _, cache = model.forward(ids, iv, cache=True, gen=gen)
    final = cache["resid"][-1][:, 1:] @ PROJ  # [B, NEW, 48]
    base_lp = torch.log_softmax(model.forward(ids, None), -1)
    r = {
        "step_entropy": float(np.mean(ents)),
        "tok_lz": float(np.mean([token_lz(ids[b, 1:].tolist()) for b in range(B)])),
        "act_lz": float(np.mean([lz_norm_bits((final[b] > final[b].median(0, keepdim=True).values)
                                              .numpy().astype(np.uint8).reshape(-1)) for b in range(B)])),
        "base_nll": float(-base_lp[:, :-1].gather(-1, ids[:, 1:, None]).mean()),
        "first_person": float(np.mean([[t in FP for t in ids[b, 1:].tolist()] for b in range(B)])),
    }
    reps = []
    for b in range(B):
        bg = list(zip(ids[b, 1:-1].tolist(), ids[b, 2:].tolist()))
        reps.append(1 - len(set(bg)) / len(bg))
    r["rep2"] = float(np.mean(reps))
    r["samples"] = [tok.decode(ids[b, 1:].tolist())[:220] for b in range(2)]
    return r


t0 = time.time()
res = {"model": MODEL, "B": B, "new_tokens": NEW, "seeds": [0, 1], "conditions": []}
conds = [("baseline", "-", 1.0, 0.0, 0.0)] + pick_conditions()
print(len(conds), "conditions", flush=True)
for fam, band, dose, kl, target in conds:
    iv = None if fam == "baseline" else {KEY.get(fam, fam): layer_dict(bands[band], dose)}
    runs = [freerun(iv, s) for s in res["seeds"]]
    r = {k: float(np.mean([x[k] for x in runs])) for k in runs[0] if k != "samples"}
    r["samples"] = runs[0]["samples"]
    res["conditions"].append({"family": fam, "band": band, "dose": dose, "kl_nat": kl, "kl_target": target, **r})
    print(f"[{time.time() - t0:5.0f}s] {fam:14s} {band:6s} dose={dose:<5} kl={kl:.2f} H={r['step_entropy']:.2f} "
          f"tok_lz={r['tok_lz']:.3f} act_lz={r['act_lz']:.3f} rep2={r['rep2']:.3f} base_nll={r['base_nll']:.2f} "
          f"fp={r['first_person']:.3f} | {r['samples'][0][:70]!r}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
print("done", time.time() - t0)
