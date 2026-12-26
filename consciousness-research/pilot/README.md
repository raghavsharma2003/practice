# Pilot 0 — an "LLM pharmacology" dose-response bench (GPT-2 medium, CPU only)

A first, deliberately small experiment for target T1 in `../SYNTHESIS.md`. It asks which content-free
perturbation of a transformer shifts the balance from learned priors toward in-context evidence, and whether
that can be told apart from equally disruptive noise.

## What it does
- `gpt2_min.py` — a ~90-line GPT-2 forward pass with five intervention points per layer: attention-logit
  temperature, attention-pathway scale, MLP-pathway scale, MLP neuron input gain, residual noise.
- `run_pilot.py` — 7 perturbation families × 4 layer bands × 3–5 doses (116 conditions). Each is placed on a
  common dose axis (KL from the unperturbed model on 16 Wikipedia passages) and scored on:
  prior access (30 capital-city facts, no context), evidence use (copying a repeated random token sequence),
  conflict (context states a false capital), output entropy and effective dimensionality.
- `analyze.py` — interpolates every family to matched doses (KL = 0.1, 0.3, 1.0) and draws the
  prior-access × evidence-use plane.
- `run_freerun.py` — "spontaneous activity" readouts in free-running generation at matched dose.

## Results
- `results/pilot0_gpt2-medium_summary.txt` — matched-dose table.
- `results/pilot0_gpt2-medium_plane.png` — figure.
- `results/pilot0_gpt2-medium.json` — every condition.
- Interpretation and caveats: section 6 of `../SYNTHESIS.md`.

## Limits
One small model, one seed, 30 facts, no confidence intervals. The component-level effect (turning down
mid-layer MLPs raises reliance on context) is already known from ParamMute, ReDeEP and PH3
(`../reports/17-novelty-check-T1-prior-vs-evidence.md`). Lempel-Ziv complexity of activations saturates near 1
under teacher forcing and for 64-token free runs, so it is not informative at this scale.

## Reproduce
Needs `torch`, `numpy`, `matplotlib`, `regex`, and GPT-2 weights converted to a safe-tensor state dict
(`convert_legacy_ckpt.py` does this with a whitelisting unpickler). Paths to the weights are hard-coded to
`/home/user/models/<name>`; change them at the top of the scripts.

    python run_pilot.py gpt2-medium results/pilot0_gpt2-medium.json
    python analyze.py results/pilot0_gpt2-medium.json
    python run_freerun.py gpt2-medium results/pilot0_gpt2-medium.json results/pilot0b_freerun_gpt2-medium.json 0.3
