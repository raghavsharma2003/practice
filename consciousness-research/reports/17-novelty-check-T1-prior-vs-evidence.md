# Novelty check: T1 (prior vs evidence under perturbation), 2026-12-25

Evidence level: search-engine extracts and repo report 12; arXiv pages could not be opened. "Not found" is not proof of absence.

**Verdict: the claim as worded is refuted in part.** Perturbing MLPs or attention and measuring context vs memory is established. The framing and the combined design were not found.

## Closest prior work
1. ParamMute, NeurIPS 2025 (https://arxiv.org/abs/2502.15543, https://github.com/OpenBMB/ParamMute): scales down mid-to-deep FFN activations (LLaMA3-8B layers 19-26); context recall under conflict rises. Covers: MLP down → more context-following.
2. ReDeEP / AARF, ICLR 2025 (https://arxiv.org/abs/2410.11414): later-layer "Knowledge FFNs" scaled down, "Copying Heads" scaled up. Covers: opposed MLP/attention control of parametric vs context.
3. PH3, Jin et al. 2024 (https://arxiv.org/abs/2402.18154): pruning late attention heads shifts eight LMs toward memory (+44%) or context (+38.5%). Covers: bidirectional attention-side control. JUICE (https://arxiv.org/abs/2503.10996) rescales heads and whole MLP/attention modules are also ablated there; its whole-layer MLP knockout did NOT consistently raise parametric answers.
4. Monea et al., ACL 2024 (https://arxiv.org/abs/2312.02073): causal mediation on recall vs grounding under conflict (Fakepedia). Covers: MLP recall and in-context grounding are separable.
5. Bigelow et al. 2025 (https://arxiv.org/abs/2511.00617): Bayesian model with separate prior (moved by steering) and evidence (in-context examples) terms. Covers: fitting prior vs evidence. Not component perturbations, as far as extracts show.
6. Minder et al., ICLR 2025 (https://arxiv.org/abs/2411.07404): one-dimensional knob for context vs prior.
7. Perturbative LLM Cognition (https://github.com/oelmiedany/perturbative-llm-cognition): attention temperature, noise and flattening on mid-late layers, labelled LSD. Covers: psychedelic framing of attention flattening; no prior/evidence measure or controls found.
8. Oneirogen (https://elifesciences.org/articles/105968): top-down/bottom-up manipulation in Wake-Sleep nets, not transformers.

## What remains new (not found)
- Explicit REBUS vs strengthened-top-down comparison in a transformer with known priors.
- Attention-logit temperature by layer band measured on recall, copying and conflict together.
- Several content-free, untargeted families placed on one KL-matched dose axis. (KL as a diagnostic is common; matching on it did not turn up as a standard protocol.)

## Defensible statement
"Building on work showing that MLP and attention interventions shift parametric-versus-context reliance, we found no prior study that compares untargeted, layer-band perturbation families at matched output KL on recall, copying and conflict in one transformer and uses the result to probe REBUS-like versus top-down-dominant accounts."

## Cautions on the pilot
- The double dissociation is largely predicted by known results (MLPs store facts; attention does copying).
- Flattening upper attention weakens evidence; it does not strengthen top-down signal. Calling it oneirogen-like is weak. Also test a perturbation that raises prior gain (MLP gain up).
- "Parametric memory = high-level prior" is an analogy; capital facts are not high-level beliefs.
- Context margin under conflict rises mechanically when recall weakens; fit the two gains separately.
- One model, 30 facts, one seed.

## Confidence
High (~90%) that the component-level effect is not new. Moderate (~65%) that the framing plus KL-matched multi-family design is unpublished.
