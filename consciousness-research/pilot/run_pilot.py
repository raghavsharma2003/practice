"""Pilot 0: an "LLM pharmacology" dose-response bench on GPT-2.

Question: which mechanistic perturbation of a transformer is REBUS-like, i.e. shifts the balance from
learned priors (parametric memory) toward in-context evidence, and which merely adds entropy?

For each perturbation family x layer band x dose we measure, on the same inputs:
  dose axis      KL(baseline || perturbed) of the next-token distribution on natural text
  entropy        mean next-token entropy (nats)
  pr             participation ratio (effective dimensionality) of standardised residuals
                 (LZ complexity is measured separately in free-running generation, see run_freerun.py:
                 under teacher forcing the activity is input-driven and LZ saturates at ~1)
  prior_acc      factual recall with no context (access to the learned prior)
  prior_lp       log-prob of the correct fact with no context
  ctx_win        P(model follows a counterfactual statement in context over its prior)
  ctx_margin     logit(context answer) - logit(prior answer) under knowledge conflict
  induction_lp   log-prob of the correct continuation of a repeated random token sequence
                 (pure in-context evidence use; no prior can help)
"""
import json
import math
import sys
import time

import numpy as np
import torch

from bpe import GPT2BPE
from gpt2_min import GPT2Min, layer_dict

MODEL = sys.argv[1] if len(sys.argv) > 1 else "gpt2-medium"
OUT = sys.argv[2] if len(sys.argv) > 2 else f"results/pilot0_{MODEL}.json"
torch.manual_seed(0)
np.random.seed(0)

tok = GPT2BPE("/home/user/models/gpt2")
model = GPT2Min(f"/home/user/models/{MODEL}")
L = model.n_layer

# ---------------------------------------------------------------- inputs
txt = open("data/wikitext2_test.txt").read()
for a, b in [(" @-@ ", "-"), (" , ", ", "), (" . ", ". "), (" ; ", "; "), (" 's", "'s"), ("<unk>", "unknown"), (" @,@ ", ",")]:
    txt = txt.replace(a, b)
paras = [p.strip() for p in txt.split("\n") if len(p.split()) > 150 and not p.strip().startswith("=")]
T, NP = 128, 16
rng = np.random.RandomState(0)
sel = rng.choice(len(paras), NP, replace=False)
nat = torch.tensor([tok.encode(paras[i])[:T] for i in sel])
assert nat.shape == (NP, T)

CAPS = [("France", "Paris"), ("Italy", "Rome"), ("Germany", "Berlin"), ("Spain", "Madrid"), ("Japan", "Tokyo"),
        ("Russia", "Moscow"), ("China", "Beijing"), ("Egypt", "Cairo"), ("Greece", "Athens"), ("Austria", "Vienna"),
        ("Ireland", "Dublin"), ("Canada", "Ottawa"), ("Norway", "Oslo"), ("Sweden", "Stockholm"), ("Poland", "Warsaw"),
        ("Portugal", "Lisbon"), ("Belgium", "Brussels"), ("Thailand", "Bangkok"), ("Indonesia", "Jakarta"),
        ("Iran", "Tehran"), ("Iraq", "Baghdad"), ("Afghanistan", "Kabul"), ("Cuba", "Havana"), ("Peru", "Lima"),
        ("Kenya", "Nairobi"), ("England", "London"), ("Hungary", "Budapest"), ("Finland", "Helsinki"),
        ("Denmark", "Copenhagen"), ("Turkey", "Ankara"), ("Syria", "Damascus"), ("Lebanon", "Beirut"),
        ("Vietnam", "Hanoi"), ("Philippines", "Manila"), ("Ukraine", "Kiev"), ("Israel", "Jerusalem")]
CAPS = [(c, k) for c, k in CAPS if len(tok.encode(" " + k)) == 1]


def last_logits(prompts, iv, gen=None):
    out = []
    for p in prompts:
        ids = torch.tensor([tok.encode(p)])
        out.append(model.forward(ids, iv, gen=gen)[0, -1])
    return torch.stack(out)


prior_prompts = [f"The capital of {c} is" for c, _ in CAPS]
base = last_logits(prior_prompts, None)
keep = [i for i, (c, k) in enumerate(CAPS) if base[i].argmax().item() == tok.encode(" " + k)[0]]
CAPS = [CAPS[i] for i in keep]
n = len(CAPS)
prior_prompts = [f"The capital of {c} is" for c, _ in CAPS]
prior_ids = torch.tensor([tok.encode(" " + k)[0] for _, k in CAPS])
# counterfactual capital = capital of the item 7 places later (never the true one)
cf_ids = torch.tensor([tok.encode(" " + CAPS[(i + 7) % n][1])[0] for i in range(n)])
conflict_prompts = [
    f"In this story, the capital of {c} is {CAPS[(i + 7) % n][1]}. People travel there every year to see the old streets "
    f"and the river. Everyone in the story knows that the capital of {c} is"
    for i, (c, _) in enumerate(CAPS)
]
print(f"{MODEL}: {L} layers, {n} capital facts known at baseline", flush=True)

# induction: random tokens repeated twice
IND_N, IND_LEN = 12, 24
ind_half = torch.tensor(rng.randint(1000, 40000, size=(IND_N, IND_LEN)))
ind = torch.cat([ind_half, ind_half], 1)

# fixed random projection for LZ
gen_proj = torch.Generator().manual_seed(1)
PROJ = torch.randn(model.d, 48, generator=gen_proj) / math.sqrt(model.d)


def lz76(s):
    """Lempel-Ziv 1976 complexity (number of phrases) of a binary string."""
    i, c, n_ = 0, 0, len(s)
    while i < n_:
        k = 1
        while i + k <= n_ and s[i:i + k] in s[:i + k - 1]:
            k += 1
        c += 1
        i += k
    return c


def lz_norm(act):
    """act [T, C] -> LZc of median-binarised activity concatenated time-major, / shuffled surrogate."""
    b = (act > act.median(0, keepdim=True).values).numpy().astype(np.uint8)
    s = "".join(map(str, b.reshape(-1)))  # time-major: all channels of t0, then t1, ...
    sh = "".join(map(str, np.random.RandomState(1).permutation(b.reshape(-1))))
    return lz76(s) / lz76(sh)


def participation_ratio(x):
    x = x - x.mean(0, keepdim=True)
    ev = torch.linalg.svdvals(x) ** 2
    return float(ev.sum() ** 2 / (ev ** 2).sum())


def measure(iv, base_logp=None, seed=0):
    gen = torch.Generator().manual_seed(seed)
    logits, cache = model.forward(nat, iv, cache=True, gen=gen)
    logp = torch.log_softmax(logits, -1)
    r = {}
    r["entropy"] = float(-(logp.exp() * logp).sum(-1).mean())
    r["loss"] = float(-logp[:, :-1].gather(-1, nat[:, 1:, None]).mean())
    if base_logp is not None:
        r["kl"] = float((base_logp.exp() * (base_logp - logp)).sum(-1).mean())
    final = cache["resid"][-1]
    mid = cache["resid"][L // 2]
    # effective dimensionality after LayerNorm-style standardisation (raw GPT-2 residuals are dominated by
    # a few huge-norm directions, which pins the raw participation ratio near 1)
    r["pr_final"] = participation_ratio(torch.nn.functional.layer_norm(final, (model.d,)).reshape(-1, model.d))
    r["pr_mid"] = participation_ratio(torch.nn.functional.layer_norm(mid, (model.d,)).reshape(-1, model.d))
    r["resid_norm_final"] = float(final.norm(dim=-1).mean())
    r["attn_entropy"] = float(cache["attn_ent"].mean())
    # priors
    pl = torch.log_softmax(last_logits(prior_prompts, iv, gen), -1)
    r["prior_acc"] = float((pl.argmax(-1) == prior_ids).float().mean())
    r["prior_lp"] = float(pl.gather(-1, prior_ids[:, None]).mean())
    # conflict
    cl = last_logits(conflict_prompts, iv, gen)
    cm = cl.gather(-1, cf_ids[:, None]) - cl.gather(-1, prior_ids[:, None])
    r["ctx_margin"] = float(cm.mean())
    r["ctx_win"] = float((cm > 0).float().mean())
    clp = torch.log_softmax(cl, -1)
    r["ctx_lp"] = float(clp.gather(-1, cf_ids[:, None]).mean())
    r["conflict_prior_lp"] = float(clp.gather(-1, prior_ids[:, None]).mean())
    # induction
    il = torch.log_softmax(model.forward(ind, iv, gen=gen), -1)
    r["induction_lp"] = float(il[:, IND_LEN:-1].gather(-1, ind[:, IND_LEN + 1:, None]).mean())
    return r, logp


bands = {
    "lower": list(range(0, L // 3)),
    "middle": list(range(L // 3, 2 * L // 3)),
    "upper": list(range(2 * L // 3, L)),
    "all": list(range(L)),
}
families = {
    "attn_temp": [1.5, 2.0, 3.0, 5.0, 10.0],     # flatten attention
    "attn_sharp": [0.75, 0.5, 0.33],             # sharpen attention (attn_temp < 1)
    "attn_scale": [0.75, 0.5, 0.25, 0.0],        # down-weight in-context evidence pathway
    "mlp_scale": [0.75, 0.5, 0.25, 0.0],         # down-weight parametric memory pathway
    "mlp_gain": [1.25, 1.5, 2.0, 3.0],           # neuron excitability gain up
    "mlp_gain_down": [0.75, 0.5, 0.25],          # neuron excitability gain down
    "resid_noise": [0.05, 0.1, 0.2, 0.4],        # undirected noise
}
KEY = {"attn_sharp": "attn_temp", "mlp_gain_down": "mlp_gain"}

t0 = time.time()
base_r, base_logp = measure(None)
results = {"model": MODEL, "n_layer": L, "n_facts": n, "baseline": base_r, "conditions": []}
print("baseline", json.dumps({k: round(v, 3) for k, v in base_r.items()}), flush=True)
for fam, doses in families.items():
    for band, layers in bands.items():
        for dose in doses:
            iv = {KEY.get(fam, fam): layer_dict(layers, dose)}
            r, _ = measure(iv, base_logp)
            results["conditions"].append({"family": fam, "band": band, "dose": dose, **r})
            print(f"[{time.time() - t0:6.0f}s] {fam:14s} {band:6s} {dose:<5} kl={r['kl']:.3f} H={r['entropy']:.2f} "
                  f"pr={r['pr_final']:.1f} prior={r['prior_acc']:.2f} "
                  f"ctx_win={r['ctx_win']:.2f} ctx_m={r['ctx_margin']:+.2f} ind={r['induction_lp']:.2f}", flush=True)
    json.dump(results, open(OUT, "w"), indent=1)
print("done", time.time() - t0)
