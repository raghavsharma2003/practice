"""Pilot 0c: brain-derived signature measures on FIXED text at matched dose (target T2 in SYNTHESIS.md).

Three readouts that mirror the better-supported psychedelic brain findings, computed on the same 16 passages
for every perturbation family x band at the tested dose closest to KL = 0.3 nats:

  ctx_org   share of representational variance explained by which passage (context) a token belongs to,
            at the middle and final layer. Brain analogue: trajectories "more organised by context"
            (Stoliker et al. 2026).
  coupling  linear CKA between an early layer (L/6) and a late layer (5L/6). Brain analogue: stronger
            coupling between sensory and association systems / compressed hierarchy (Girn et al. 2022, 2026).
  dim       participation ratio of standardised residuals at the middle and final layer.
"""
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

from bpe import GPT2BPE
from gpt2_min import GPT2Min, layer_dict

MODEL, PILOT, OUT = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3]
TARGET = float(sys.argv[4]) if len(sys.argv) > 4 else 0.3
tok = GPT2BPE("/home/user/models/gpt2")
model = GPT2Min(f"/home/user/models/{MODEL}")
L, d = model.n_layer, model.d
bands = {"lower": list(range(0, L // 3)), "middle": list(range(L // 3, 2 * L // 3)),
         "upper": list(range(2 * L // 3, L)), "all": list(range(L))}
KEY = {"attn_sharp": "attn_temp", "mlp_gain_down": "mlp_gain"}

txt = open("data/wikitext2_test.txt").read()
for a, b in [(" @-@ ", "-"), (" , ", ", "), (" . ", ". "), (" ; ", "; "), (" 's", "'s"), ("<unk>", "unknown"), (" @,@ ", ",")]:
    txt = txt.replace(a, b)
paras = [p.strip() for p in txt.split("\n") if len(p.split()) > 150 and not p.strip().startswith("=")]
T, NP, SKIP = 128, 32, 16
sel = np.random.RandomState(0).choice(len(paras), NP, replace=False)
nat = torch.tensor([tok.encode(paras[i])[:T] for i in sel])


def ctx_org(x):  # x [NP, T', d]
    x = F.layer_norm(x, (d,))
    grand = x.mean((0, 1), keepdim=True)
    between = ((x.mean(1, keepdim=True) - grand) ** 2).sum() * x.shape[1]
    total = ((x - grand) ** 2).sum()
    return float(between / total)


def cka(x, y):
    x = x - x.mean(0, keepdim=True)
    y = y - y.mean(0, keepdim=True)
    return float(((x.T @ y) ** 2).sum() / (torch.linalg.norm(x.T @ x) * torch.linalg.norm(y.T @ y)))


def pr(x):
    x = F.layer_norm(x, (d,)).reshape(-1, d)
    ev = torch.linalg.svdvals(x - x.mean(0, keepdim=True)) ** 2
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def measure(iv, base_logp=None):
    logits, cache = model.forward(nat, iv, cache=True, gen=torch.Generator().manual_seed(0))
    logp = torch.log_softmax(logits, -1)
    R = cache["resid"][:, :, SKIP:]
    lo, mid, hi, fin = R[L // 6], R[L // 2], R[5 * L // 6], R[-1]
    r = {"ctx_org_mid": ctx_org(mid), "ctx_org_final": ctx_org(fin),
         "coupling_lo_hi": cka(F.layer_norm(lo, (d,)).reshape(-1, d), F.layer_norm(hi, (d,)).reshape(-1, d)),
         "dim_mid": pr(mid), "dim_final": pr(fin),
         "entropy": float(-(logp.exp() * logp).sum(-1).mean())}
    if base_logp is not None:
        r["kl"] = float((base_logp.exp() * (base_logp - logp)).sum(-1).mean())
    return r, logp


groups = {}
for c in PILOT["conditions"]:
    groups.setdefault((c["family"], c["band"]), []).append(c)
base, base_logp = measure(None)
res = {"model": MODEL, "target_kl": TARGET, "baseline": base, "conditions": []}
print("baseline", {k: round(v, 3) for k, v in base.items()}, flush=True)
for (fam, band), cs in groups.items():
    best = min(cs, key=lambda c: abs(math.log(max(c["kl"], 1e-4) / TARGET)))
    if abs(math.log(max(best["kl"], 1e-4) / TARGET)) > math.log(1.8):
        continue
    r, _ = measure({KEY.get(fam, fam): layer_dict(bands[band], best["dose"])}, base_logp)
    res["conditions"].append({"family": fam, "band": band, "dose": best["dose"], **r})
    print(f"{fam:14s} {band:6s} dose={best['dose']:<5} kl={r['kl']:.2f} ctx_mid={r['ctx_org_mid']:.3f} ctx_fin={r['ctx_org_final']:.3f} "
          f"coupling={r['coupling_lo_hi']:.3f} dim_mid={r['dim_mid']:.1f} dim_fin={r['dim_final']:.1f} H={r['entropy']:.2f}", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
