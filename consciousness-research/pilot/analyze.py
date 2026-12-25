"""Summarise pilot 0: where does each perturbation sit in the (prior access, evidence use) plane at matched dose?

For every family x band we interpolate each readout (in log-KL) to fixed KL "doses" and report the change
from baseline. Rows whose tested doses do not bracket the target KL are skipped.
"""
import json
import math
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

path = sys.argv[1]
r = json.load(open(path))
base = r["baseline"]
TARGETS = [0.1, 0.3, 1.0]
KEYS = ["prior_lp", "induction_lp", "ctx_lp", "conflict_prior_lp", "ctx_margin", "entropy", "pr_final"]

groups = {}
for c in r["conditions"]:
    groups.setdefault((c["family"], c["band"]), []).append(c)


def interp(cs, key, target):
    cs = sorted(cs, key=lambda c: c["kl"])
    xs = [math.log(c["kl"]) for c in cs]
    ys = [c[key] for c in cs]
    t = math.log(target)
    if not (xs[0] <= t <= xs[-1]):
        return None
    return float(np.interp(t, xs, ys))


rows = []
for (fam, band), cs in groups.items():
    for t in TARGETS:
        vals = {k: interp(cs, k, t) for k in KEYS}
        if vals["prior_lp"] is None:
            continue
        rows.append({"family": fam, "band": band, "kl": t, **{k: vals[k] - base[k] for k in KEYS}})

out = []
out.append(f"Model {r['model']}, {r['n_facts']} facts. Change from baseline at matched natural-text KL.")
out.append("d_prior = change in log-prob of a trained fact with no context (prior access; negative = prior weakened)")
out.append("d_evid  = change in log-prob of repeated random tokens (pure in-context evidence use)")
out.append("d_ctx   = change in log-prob of the counterfactual answer stated in context, under conflict")
out.append("bias    = d_evid - d_prior  (>0: evidence favoured over prior = REBUS-like; <0: prior favoured)")
out.append("")
for t in TARGETS:
    out.append(f"--- KL = {t} nats")
    out.append(f"{'family':14s} {'band':7s} {'d_prior':>8} {'d_evid':>8} {'d_ctx':>8} {'bias':>8} {'d_entropy':>9} {'d_dim':>7}")
    sel = sorted([x for x in rows if x["kl"] == t], key=lambda x: -(x["induction_lp"] - x["prior_lp"]))
    for x in sel:
        out.append(f"{x['family']:14s} {x['band']:7s} {x['prior_lp']:8.2f} {x['induction_lp']:8.2f} {x['ctx_lp']:8.2f} "
                   f"{x['induction_lp'] - x['prior_lp']:8.2f} {x['entropy']:9.2f} {x['pr_final']:7.1f}")
    out.append("")
text = "\n".join(out)
print(text)
open(path.replace(".json", "_summary.txt"), "w").write(text)

# figure: prior access vs evidence use at KL = 0.3
fig, ax = plt.subplots(figsize=(8.5, 7))
colors = {"attn_temp": "#1f77b4", "attn_sharp": "#17becf", "attn_scale": "#2ca02c", "mlp_scale": "#d62728",
          "mlp_gain": "#ff7f0e", "mlp_gain_down": "#9467bd", "resid_noise": "#7f7f7f"}
markers = {"lower": "v", "middle": "s", "upper": "^", "all": "o"}
for x in rows:
    if x["kl"] != 0.3:
        continue
    ax.scatter(x["prior_lp"], x["induction_lp"], c=colors[x["family"]], marker=markers[x["band"]], s=90,
               edgecolor="k", linewidth=0.5)
    ax.annotate(f"{x['family']}/{x['band']}", (x["prior_lp"], x["induction_lp"]), fontsize=7,
                xytext=(4, 4), textcoords="offset points")
lim = [min(ax.get_xlim()[0], ax.get_ylim()[0]), 0.3]
ax.plot(lim, lim, "k--", lw=0.8, alpha=0.5)
ax.axhline(0, c="k", lw=0.5)
ax.axvline(0, c="k", lw=0.5)
ax.set_xlabel("change in prior access (log-prob of trained fact, no context)")
ax.set_ylabel("change in evidence use (log-prob of in-context repetition)")
ax.set_title(f"{r['model']}: every perturbation at the same dose (KL = 0.3 nats)\n"
             "above the diagonal = evidence favoured over priors (REBUS-like); below = priors favoured")
fig.tight_layout()
fig.savefig(path.replace(".json", "_plane.png"), dpi=150)
