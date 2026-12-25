# Portable measures: complexity, criticality, integration and dynamics applied to artificial networks

*Domain report 14 of 16. Compiled 2026-12-25.*

**Fact-check status (2026-12-25): partial.** A second pass could reach GitHub only (web search exhausted; arXiv and Nature hosts not reachable). Repository numbers and the own-calc tables were checked and mostly hold. **The ablation claim, one "gap" (number 10) and the PsiConnect stimulus statement were corrected.** Claims tagged [X] were not independently verified. See the [Verification log](#verification-log-independent-fact-check).

**How this was sourced (read first).** arXiv, bioRxiv, PMC and publisher pages were unreachable by fetch, and the shared web-search budget ran out before I finished. Evidence tags:

- **[R]** I read the primary source directly: the full PDF of the synergistic-core paper, or repository READMEs, docs and result files.
- **[X]** The claim comes from a search-tool extract of the primary paper. I did not read the paper.
- **[08]**, **[01]**, **[05]** The claim is taken from that sibling report, which holds the citation trail.
- **[own calc]** My own small simulation (numpy, seed 0; settings given with the numbers).
- **[UNVERIFIED]** From memory, or not confirmed anywhere.

Report 08 already translates the brain-side measures into transformer formulas one by one. This report covers what happens when people *actually run* such measures on artificial networks, what breaks, and which measures deserve a place in the battery.

## TL;DR

- **No existing measure transfers from brain to LLM with its interpretation intact.** The formulas port. The inference "higher means more conscious, or more psychedelic" does not.
- **Perturbational complexity has been tried on LLMs, and the one GitHub project that did so retracted its interpretation.** With a correctly paired contrast, PCI *rises* as the model is destroyed. Spearman(integrity, PCI) is −0.57 in GPT-2, −0.83 in Qwen2.5-0.5B and −0.97 in Qwen2.5-1.5B ([sleeping-llm](https://github.com/epilefelipe/sleeping-llm/blob/main/docs/METRIC_REFRAME.md)) [R].
- **The "synergistic core" of LLMs is real as a layer profile but fragile as a causal claim.** Two third-party reproductions give synergistic-first ablation at 0.5× to 5.2× random damage at 30% of heads. It is large (2.2× to 5.2×) in three runs, weak (1.2× to 1.3×) in two, about equal in Gemma-3-4B-it (1.06×) and reversed in Pythia-1B. At 37% of heads two of the three "final" marimeireles runs fall below random (0.85×) [R; corrected by fact-check].
- **ΦID synergy on head norms is heavily confounded by autocorrelation.** One replicator found r = 0.97 between per-head synergy and lag-1 autocorrelation [R]. I can produce a 200-fold rise in "synergy" by changing autocorrelation alone [own calc].
- **Text moves these measures more than weights do.** In the one test (Gemma-3-4B), swapping the text shifts head-synergy rankings 1.3 to 4 times as much as swapping base for instruction-tuned weights [R]. A drug effect measured on freely generated text is therefore uninterpretable without a fixed-text control.
- **Psychedelic ΦID results depend on normalisation.** The five-drug 2026 preprint does not find a general rise in higher-order integration. It reports cortical populations becoming "alike, but not necessarily together" [X].
- **LLM dynamics are now properly studied.** Temperature and activation steering drive a continuous feedback loop between repetition and chaos in models from 0.5B to 72B ([Jones 2026](https://arxiv.org/abs/2610.31692)) [R: README]. Steering doses need not have smooth dose-response curves.
- **The best "flattened landscape" analogue is loop-escape barrier height.** Escape from repetition loops follows an Arrhenius law, with fitted-versus-measured barrier correlation 0.997 ([Farid 2026](https://github.com/maorfarid1/three-clocks)) [R: README and result file]. This is close to true by construction, because softmax is a Boltzmann distribution (the author says so). It is a usable measure, not a surprising finding.
- **Workspace and ignition measures exist for LLMs**, but Dehaene and Naccache say ignition "remains to be fully demonstrated" [X].
- **I found no study aligning psychedelic-state brain data to LLM representations.** The open PsiConnect dataset (62 people, CC0) includes a guided-meditation condition that might make a first attempt feasible.
- **Recommendation:** use a small battery of 8 measures on fixed text, dose-matched by KL, and validate it first on known perturbations (noise, damping, temperature). Any measure that cannot separate "drug" from "noise" should be dropped before the drug experiment.

## Findings

### 1. Three choices that determine every result

**What is time?** Transformers permit several. The synergistic-core authors say so explicitly and take each generated token as one time step ([Urbina-Rodriguez et al. 2026](https://arxiv.org/abs/2601.06851)) [R]. Farid separates three "clocks": depth, training and generation ([arXiv 2611.21983](https://arxiv.org/abs/2611.21983)) [R: README].

**What is a unit?** Options are attention heads, MLP neurons, SAE (sparse autoencoder) features or principal components. Raw residual dimensions are a poor choice, because LZ and avalanche statistics depend on the basis.

**Is the text fixed or free?** This matters most. The philkre reproduction ran a 2×2 of weights by text on Gemma-3-4B [R]:

| Comparison of head-synergy rankings (Spearman ρ) | Value |
|---|---|
| Same model, two halves of the prompts (noise floor) | 0.87 to 0.92 |
| Tuned vs base weights, same text | 0.73 to 0.75 |
| Same model, different text | 0.44 to 0.50 |

A perturbed model writes different text. Free-running effects therefore mix the state change with a change in input. This also mirrors human data, where stimulation shrinks the LZ effect of LSD ([Mediano et al. 2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10853937/)) [X].

### 2. Lempel-Ziv complexity (LZ)

**Definition.** Binarise a signal, count the distinct phrases in an LZ parse, then normalise by a surrogate.

**Psychedelic direction.** Up in spontaneous M/EEG for ketamine, LSD and psilocybin ([Schartner et al. 2017](https://www.nature.com/articles/srep46421)) and for DMT ([Timmermann et al. 2019](https://www.nature.com/articles/s41598-019-51974-4)) [X]. Three limits apply:

- *Not specific.* In fMRI (N = 79, 255 sessions), stimulants raise LZ too ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1.full)) [X].
- *Context-dependent.* Under psilocybin, LZ was similar across eyes-closed conditions but *reduced* during the eyes-open film ([Stoliker et al. 2026](https://www.nature.com/articles/s41586-026-10910-z)) [X].
- *Not durable by default.* A 2026 preprint on naturalistic users found *lower* eyes-open complexity, against its hypothesis ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.03.30.711922v1.full)) [X].

**In ANNs.** I found no peer-reviewed use of LZ on LLM hidden states as a state measure. Near misses:

- [Zhang et al., ICLR 2025](https://arxiv.org/abs/2410.02536) use LZ to grade *training data* [X].
- [Salvi & Wolfson, AGI-2026](https://arxiv.org/abs/2608.28824) apply LZ to GPU *power-throttle traces* and report a rise on emotional trials in Llama-3.1-70B but not Llama-2-7B [X]. This is not a measure of model computation, and output length and compute load are obvious confounds.

**Pitfall: autocorrelation and noise.** For AR(1) signals (T = 1024, 40 repeats) [own calc]:

| AR coefficient | LZ / shuffled surrogate | LZ / phase-randomised surrogate |
|---|---|---|
| 0.0 | 1.00 | 1.00 |
| 0.6 | 0.87 | 1.00 |
| 0.9 | 0.56 | 1.00 |

- Shuffle-normalised LZ is largely an inverse autocorrelation meter.
- Adding white noise to the 0.9 signal raises shuffle-normalised LZ from 0.57 to 0.80 at 30% noise variance. *Injecting noise into activations will "succeed" at raising LZ, trivially.*
- Phase-randomised normalisation removes the linear part, leaving only nonlinear structure.

**Recipe.**
1. Teacher-force fixed text of at least 1,000 tokens.
2. Record head-output norms or SAE features.
3. Binarise each unit at its median and compute LZ76 per unit.
4. Report LZ against both shuffled and phase-randomised surrogates, plus lag-1 autocorrelation.
5. For multichannel LZ, average over random unit orders.

### 3. Perturbational complexity (PCI)

**Definition.** Perturb, keep the statistically significant part of the response, and measure its LZ complexity normalised by source entropy.

**Psychedelic direction.** Unchanged. Psilocybin left PCI alone while raising spontaneous diversity ([Ort et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373)) [X]. Sub-anaesthetic ketamine showed the same split ([PMC7682856](https://pmc.ncbi.nlm.nih.gov/articles/PMC7682856/)) [X]. A model reducing K⁺ conductance reproduces it ([Sci Rep 2026](https://www.nature.com/articles/s41598-026-67805-2)) [X]. I found no PCI data for LSD or DMT.

**In LLMs.** One project found (unreviewed, unusually candid; a PCI-like proxy also exists for synthetic agents, see below): [sleeping-llm](https://github.com/epilefelipe/sleeping-llm) [R]. Its lessons:

1. **The baseline must carry the same intervention.** The project first computed `H(lesion, pulse) − H(intact, no pulse)`, which gives a non-zero "response" to a zero-amplitude pulse. The correct contrast is `H(lesion, pulse) − H(lesion, no pulse)`.
2. **Corrected PCI goes the wrong way.** It increases with residual damping in all three models run end to end, more strongly at larger size. (A fourth, Qwen3-4B, gave ρ = +0.58 on aggregated norms under a different threshold; the author treats it as a confounded outlier.)
3. **The matrix is tiny.** One run had 36 layers × 14 tokens, against about 100 sources × hundreds of samples clinically.
4. **A software trap.** In transformers ≥ 5, `output_hidden_states` records a block's output *before* user hooks on that block run, so intervention effects can be mis-recorded.

A plausible reason for item 2 is that an identity-like residual stream passes a pulse on almost unchanged, and damping alters relative scale rather than cutting communication. That is my hypothesis, not a finding. **One result in the same repository cuts against it** (added by fact-check): a directional variant, `PCI_dir` (unit-normalised activations, Qwen2.5-0.5B, `exp13`), falls from 0.26 intact to 0.00 in an identity-freeze control but *rises* to 0.85 under α = 0.05 damping ([report](https://github.com/epilefelipe/sleeping-llm/blob/main/docs/EXPERIMENT_06_REPORT.md)) [R]. So it falls under one kind of damage only. The same repository warns that experiments 09 and 12–16 read `hidden_states` under transformers 5.20 and have not been re-quantified after the hook problem in item 4.

**Related, not LLMs:** a PCI-like proxy in synthetic agents *fell* when a workspace module was added ([arXiv 2512.19155](https://arxiv.org/abs/2512.19155), via reports 05 and 08) [UNVERIFIED].

**Recipe.**
1. Fix the text. Add a small impulse at one (layer, token), scaled to about 1% of residual norm, and check linearity by halving it.
2. Take the paired difference over all later layers and at least 256 later tokens.
3. Threshold per layer by a bootstrap maximum statistic from jittered baselines.
4. Compute LZ divided by source entropy, over many impulse sites.
5. **Gate:** zero pulse must give exactly zero. Report response *extent* and *duration* separately from LZ.

### 4. Entropy: outputs versus activations

These are different quantities.

- **Output entropy** is set partly by a dedicated mechanism. "Entropy neurons" write into the unembedding's null space and act through the final LayerNorm scale ([Stolfo et al., NeurIPS 2024](https://arxiv.org/abs/2406.16254)) [X]. Output entropy can therefore change with little change in representational content.
- **Activation entropy** depends on token count, basis, estimator and a few massive dimensions.

**Psychedelic direction.** "Brain entropy" is not a single construct. In the 14-metric psilocybin study, 8 of 14 metrics showed no association, and metrics correlated poorly with one another ([McCulloch et al. preprint v3](https://www.medrxiv.org/content/10.1101/2023.07.03.23292164v3.full)) [X]. Counts differ across versions of that paper.

**Temperature analogue.** GPT-2 text shows transition-like behaviour as sampling temperature varies ([Nakaishi et al. 2024](https://arxiv.org/abs/2406.05335)) [X]. A second group reports a transition near T ≈ 0.8, and another paper disputes the location ([arXiv 2503.06330](https://arxiv.org/abs/2503.06330)) [X]. Sampling temperature alters only the readout. It is a *control condition* here, not a candidate drug.

**Recipe.** Record next-token entropy, KL to baseline, and semantic entropy across samples. Always ask whether an effect survives refitting sampling temperature to match output entropy.

### 5. Intrinsic dimension and participation ratio

**Known LLM profile.** Intrinsic dimension peaks in intermediate layers. The peak shrinks on random text and is absent in untrained models ([Cheng et al., ICLR 2025](https://arxiv.org/abs/2405.15471)) [X].

**Brain analogue.** Siegel's spatial-complexity measure (NGSC) is a normalised eigenvalue entropy, and it rises under psilocybin [08].

**Pitfalls** [own calc, 768 dimensions]:

| Tokens | Participation ratio, isotropic (true value 768) | Same, with one dimension at 100× SD |
|---|---|---|
| 128 | 109 | 1.17 |
| 512 | 306 | 1.16 |
| 8,192 | 702 | 1.16 |

- Token count biases the estimate severely, so match it exactly.
- One outlier dimension pins the ratio near 1. LLMs have these: massive activations cause both "compression valleys" and attention sinks ([arXiv 2510.06477](https://arxiv.org/abs/2510.06477)) [X].
- Isotropic noise raises dimension for trivial reasons.

This project's own running GPT-2-medium pilot already shows the divergence. Flattening attention in the lower third of layers at 10× temperature moved final-layer participation ratio from 6.6 to 38.7, while next-token entropy rose from 3.8 to 6.2 nats and factual recall fell to 0 (`pilot/results/`) [R]. *Higher dimension there reflects a broken model, not an expanded one.* The same log also shows that dimension does not track damage one-to-one: the same dose in the upper layers raised participation ratio to 32 while factual recall stayed at 0.90.

**Recipe.** Drop the first token. Report participation ratio raw, per-dimension standardised and with top outlier dimensions removed. Add a nearest-neighbour estimator (TwoNN or GRIDE). Compare with a random-text control.

### 6. Criticality, chaos and landscapes

**Psychedelic direction: contested.** DMT moved alpha-band dynamics *away* from criticality, towards subcritical, tracking ego-dissolution ([bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.02.08.636868v1.full)) [X]. "Psychedelics push the brain to criticality" should not be used as a target.

**Depth.**
- [Recurrent Self-Attention Dynamics](https://arxiv.org/abs/2505.19458) reports that normalisation keeps the largest Lyapunov exponent near zero, and that the best models sit slightly on the chaotic side [X].
- Farid's Pythia runs show per-layer expansion rising with training. In Pythia-160M, late-layer relative exponents go from about 0.4 at initialisation to about 2.0 to 2.5 when trained, while the depth-averaged exponent of the full stack moves only from 0.45 to 0.58 (`exp1_ftle/ftle.py`, `results/exp1.json`) [R]. Layers stretch strongly, but in *misaligned* directions. Per-layer spectra alone therefore mislead.

**Generation.**
- [Jones 2026](https://arxiv.org/abs/2610.31692) feeds the expected next-token embedding back in. Temperature and steering strength move the loop between periodic orbits and chaos, with period doubling. Changing only batch layout altered the text of 173 of 192 chaotic loops against 7 of 192 periodic ones [R: README]. Transfer to ordinary sampled generation was not tested [X].
- **Hysteresis under sampling (added by fact-check).** The same neural-shrimp repository holds an exploratory draft on *sampled* self-dialogue (Qwen2.5-0.5B-Instruct, T = 0.7, hostility steering at layer 12). Capture persists after the dose returns, with a wide hysteresis loop; hostility is scored by a toxicity classifier, and the growing context itself carries memory ([draft](https://github.com/tdj28/neural-shrimp/blob/main/paper/dialogue/dialogue-study-draft.tex)) [R: source]. It is not in the arXiv article.
- [Chaos in reason](https://arxiv.org/abs/2607.27805) claims chaos-like chain-of-thought trajectories. An automated review notes that no decisive positive-exponent test is given [X].

**Avalanches.** One search found no neuronal-avalanche analysis of transformer activations. A second was blocked by the search limit, so treat the absence as provisional. Power laws alone do not establish criticality. Even in brain data the deviation-from-criticality coefficient is biased upward with few avalanches ([edgeofpy source](https://github.com/jnobyrne/edgeofpy/blob/main/edgeofpy/avalanche.py)) [R]. An accompanying paper, arXiv 2612.31634, is **[UNVERIFIED]**: the repository's README and CITATION file show no such ID.

**Landscape.** LSD and psilocybin lower the estimated control energy for brain-state transitions ([Singleton et al. 2022](https://www.nature.com/articles/s41467-022-33578-1)) [X], though report 08 shows this may reduce to centroid distance. LLMs offer three cleaner options:

- **Loop-escape barrier.** Escape from repetition loops is Arrhenius, with the logit gap as barrier. The saturated barrier grows from 3.0 to 4.8 across Pythia 70M to 1B, and coherent text occupies a window of T ≈ 0.7 to 0.9 [R: README].
- **Hopfield view.** Attention is one update of a modern Hopfield network. Inverse temperature β selects between single-pattern retrieval, metastable averaging over a subset, and global averaging ([Ramsauer et al. 2020](https://arxiv.org/abs/2008.02217)) [X]. Lower β in attention is therefore a principled "flattening". Note that real transformers have no global energy function. The [Energy Transformer](https://arxiv.org/abs/2302.07253) had to be built to have one.
- **Minimum steering norm** that flips a decision.

**Recipe.**
1. Finite-time Lyapunov exponent: Jacobian-vector products for both per-layer and full-stack growth, normalised by residual norm.
2. Token-time divergence: two runs differing by a tiny embedding perturbation on *fixed* text (does it decay?), then in free generation with shared sampling noise.
3. Loop-escape barrier across doses.
4. Fine dose grid swept *up and down* to detect hysteresis.

### 7. Information decomposition

**Definition.** ΦID splits the information two units carry about their joint future into 16 atoms. "Synergy" here means the synergy-to-synergy atom and "redundancy" the redundancy-to-redundancy atom.

**Psychedelic direction: unsettled.**
- Raw atoms fall in MEG. After null-model normalisation (NuMIT), synergy is consistently higher under LSD, psilocybin and ketamine ([Liardi et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12614810/)) [X].
- ["Psychedelics restructure information in the human brain"](https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full) (M/EEG, five compounds, N = 80) finds reduced self-coupling, most robust for LSD and ketamine. Relative "Oneness" rises for classical drugs and *falls* for 5-MeO-DMT. It finds no robust across-the-board rise in higher-order integration [X].
- ["Psychedelics restructure the global workspace"](https://www.biorxiv.org/content/10.64898/2026.09.28.755172v1) (fMRI) reports more "gateway" regions in frontoparietal and dorsal-attention networks, unlike MDMA and amphetamine [X].

**The LLM result** ([Urbina-Rodriguez et al., arXiv 2601.06851](https://arxiv.org/abs/2601.06851); the authors include Rosas, Luppi and Mediano) [R]:
- *Method.* L2 norm of each attention head's output over 100 generated tokens; pairwise ΦID; rank(synergy) − rank(redundancy) per head; 6 task categories; Gemma 3, Llama 3, Qwen 3 and DeepSeek V2 Lite.
- *Profile.* Middle layers synergistic, early and late layers redundant. The pattern is absent early in Pythia training.
- *Topology.* The synergy graph has higher global efficiency; the redundancy graph is more modular.
- *Causal tests.* Ablating synergistic heads changes behaviour more than random ablation. Reinforcement learning restricted to the synergistic 50% of heads beats random (Hedges' g ≈ 1.4) and redundant (g ≈ 5.0). Supervised fine-tuning shows no difference.
- *Caveats.* Five runs per arm, and the best of six checkpoints is reported. The authors concede that the L2 norm is a crude proxy.

**Third-party reproductions** (all unreviewed) [R]. Ratio is synergistic-first KL divided by mean random-order KL at 30% of heads. The marimeireles rows were recomputed by the fact-check:

| Repository | Model | Ratio |
|---|---|---|
| [philkre](https://github.com/philkre/synergistic-cores) | Gemma-3-4B-it | 2.6 |
| philkre | Qwen3-4B-Base | 5.2 |
| [marimeireles](https://github.com/marimeireles/rep-synergy-llm) final CSVs, my computation | Gemma-3-4B | 2.2 |
| same | Qwen3-8B | 1.2 |
| same | Gemma-3-12B-it | 1.3 |
| same, `results/ablation/` (not in final folder) | Gemma-3-4B-it | 1.06 (0.57 at 50%) |
| same, `pythia1b_ablation_concat.csv` | Pythia-1B | 0.54 (0.44–0.54 at 12 to 37%, opposite sign) |
| same, `pythia1b_ablation.csv` (per-prompt) | Pythia-1B | 0.75 (1.13–1.27 at 12 to 20%) |

- In the marimeireles data, individual random orders overlap the synergistic curve by 50% of heads.
- **The ratio depends strongly on the fraction ablated.** Final-folder ratios at 12 / 20 / 30 / 37 / 50%: Gemma-3-4B 0.86 / 1.15 / 2.23 / 1.64 / 0.99; Qwen3-8B 1.13 / 1.26 / 1.23 / 0.85 / 1.14; Gemma-3-12B-it 1.74 / 1.31 / 1.26 / 0.85 / 0.75. Do not quote the 30% figure alone, and pre-register an area-under-curve statistic.
- The same model (Gemma-3-4B-it) gives 2.6 in philkre and 1.06 in marimeireles, so the pipeline matters as much as the model.
- philkre also reports that the synergistic core carries no special information for jailbreak detection (no better than random head sets).
- The MATH result shrinks. In philkre's rerun, synergistic damage cost 4.4 points more than random (52.0% vs 56.4%), against 16 points in the paper, and only one of three random draws differed significantly.
- **Per-prompt synergy is too noisy to use.** Split-half reliability was 0.14, against 0.64 for plain head activations. Pool over many prompts.

**The autocorrelation confound.** The marimeireles investigation found per-head synergy and redundancy correlated at about 0.9 in LLMs (it cites about −0.4 in brains), and synergy tracking lag-1 autocorrelation at r = 0.97. I confirmed the mechanism with two series sharing a common input and having *no directed coupling to each other* (Gaussian ΦID, minimum-mutual-information redundancy) [own calc]. The coupling strength was not recorded; the fact-check reproduces the table closely with a shared-noise fraction of 0.3 to 0.5, and gets synergy of about 1.0 nat at autocorrelation 0.8, T = 6,000, **with no shared input at all**:

| Autocorrelation | Synergy atom, T = 100 (nats) | Synergy atom, T = 6,000 | Redundancy, T = 100 |
|---|---|---|---|
| 0.0 | 0.003 | 0.0001 | 0.001 |
| 0.5 | 0.186 | 0.268 | 0.011 |
| 0.8 | 0.701 | 0.963 | 0.038 |

So "persistent synergy" largely restates that each unit predicts itself. The preprint's "reduced self-coupling" finding in brains may be the same axis. **Any perturbation that changes token-to-token persistence will change synergy.**

**Recipe.**
1. Fixed text, at least 60 prompts, concatenated to at least 6,000 tokens.
2. [phyid](https://github.com/Imperial-MIND-lab/integrated-info-decomp) at lag 1, discrete and Gaussian.
3. Report raw atoms, NuMIT-normalised atoms, per-pair balance syn/(syn+red), and lag-1 autocorrelation.
4. Null: independently time-shifted head series, which preserve autocorrelation.
5. Claim integration only if an effect survives matching on autocorrelation.

### 8. Integrated information (Φ)

- [Li 2025](https://arxiv.org/abs/2506.22516) applied IIT 3.0 and 4.0 estimates to LLM representations from Theory-of-Mind tests and found no statistically significant signature in current transformers [X]. Representations were compressed to about four nodes, which may itself determine the answer.
- IIT concerns *physical* causal structure. Its proponents hold that no software qualifies a digital computer, and strictly feedforward systems have Φ = 0 ([Findlay et al.](https://arxiv.org/abs/2412.04571)) [05]. **No activation edit can alter IIT's verdict, so Φ should not be in the battery.** Call ΦID quantities "information dynamics", never Φ.

### 9. Functional connectivity and graphs

- **Psychedelic direction.** Transmodal-to-unimodal coupling rises, while within-network loss is weak and variable ([Girn et al. 2026](https://www.nature.com/articles/s41591-026-04287-9)) [X]. Lower modularity also occurs with stimulants (medRxiv 2026, above) [X].
- **In LLMs.** [Graph probing](https://arxiv.org/abs/2506.01042) builds neuron-by-neuron correlation graphs over tokens. It predicts perplexity up to 130% better than probes on activations, even with 1% of edges kept [X]. The synergistic-core paper adds efficiency and modularity [R]. I found no rich-club analysis of an LLM.
- **Pitfall.** Correlation graphs over tokens mostly reflect shared text statistics.

**Recipe.** Define communities (early, middle, late, or data-driven) on baseline and hold them fixed. Report within- and between-community coupling and participation coefficient. The direct mega-analysis analogue is coupling between *middle-layer* and *early/late* heads. Then use what brains cannot offer: verify each changed edge by path patching.

### 10. Time: metastability, trajectories, drift, timescales, waves

- **Metastability.** Self-attention models provably linger in multi-cluster states before collapsing to one cluster ([Geshkovski et al. 2024](https://arxiv.org/abs/2410.06833)) [X]. That is metastability over *depth* in idealised models. I found nothing on token-time metastability in LLMs.
- **Trajectory curvature.** Trained models straighten sentence trajectories across layers ([Hosseini & Fedorenko, NeurIPS 2023](https://arxiv.org/abs/2311.04930)). Contextual curvature correlates with output entropy in GPT-2 XL and Pythia-2.8B ([King et al., ICML 2026](https://arxiv.org/abs/2604.23985)), and human language regions show straightening too ([Xu & Tang, CCN 2025](https://2025.ccneuro.org/abstract_pdf/Xu_2025_Temporal_Straightening_Predictive_Mechanism_Human_Language.pdf)) [X]. This is an **under-used portable measure**: one formula, both substrates, a trained-versus-untrained control. I found no use of it under psychedelics.
- **Drift within a context.** Representations can reorganise suddenly to match structure given in context, though they do not fully override pretrained semantics ([Park et al., ICLR 2025](https://arxiv.org/abs/2501.00070)) [X]. A follow-up argues that induction circuits explain the behaviour ([ICLR 2026](https://iclr.cc/virtual/2026/poster/10012124)) [X]. This is a ready-made prior-versus-context assay for REBUS (relaxed beliefs under psychedelics).
- **Intrinsic timescales.** My search found no study of psychedelics. **LLM layers are not untouched** (correction): Chien, Zhang & Honey, *Mapping the timescale organization of neural language models* (ICLR 2021), and Tamkin et al., *Language Through a Prism* (NeurIPS 2020), analyse timescales by layer. Both come from the fact-checker's background knowledge and were not re-opened [UNVERIFIED]. In vision networks, response timescales rise along the hierarchy but intrinsic timescales *fall* ([PLOS Comp Biol](https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014653)) [X].
- **Principal gradient.** Contracts under LSD and psilocybin ([Girn et al.](https://www.biorxiv.org/content/10.1101/2020.05.01.072314.full.pdf)) [X]. Analogue: diffusion map of the head-by-head affinity matrix, aligned to baseline.
- **Travelling waves.** DMT shifts EEG from backward to forward waves ([Alamia et al. 2020](https://elifesciences.org/articles/59784)) [X]. **The analogy breaks**: within a transformer pass nothing travels downward. A meaningful substitute is the ratio of in-context influence to parametric-prior influence on the output.

### 11. Brain-LLM alignment

- **Classic results.** Transformers predicted nearly 100% of *explainable* variance in responses to sentences ([Schrimpf et al. 2021](https://web.mit.edu/evlab/assets/papers/Schrimpf_et_al_2021_PNAS.pdf)). Brain responses reflect longer-range hierarchical prediction ([Caucheteux et al. 2023](https://www.nature.com/articles/s41562-022-01516-2)). Deeper layers match later activity in language areas ([Goldstein et al. 2025](https://www.nature.com/articles/s41467-025-65518-0); an author correction exists) [X].
- **Critique.** A Nature Communications paper finds shuffled train-test splits inflated many results. Under contiguous splits, position and word rate accounted for much of the predictivity, and for all of it in untrained models ([Hadidi, Feghhi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC13324000/)) [X].
- **Under psychedelics.** I found none. The closest is Stoliker et al. 2026, which used CEBRA embeddings, not language models. It found *more* context-aligned structure under psilocybin [X]. That cuts against "psychedelics = noise".

**Feasibility.** [PsiConnect (ds006110)](https://github.com/OpenNeuroDatasets/ds006110) covers 62 participants before and after 19 mg psilocybin, with rest, **guided meditation**, music and film, under CC0 [R]. If the meditation is spoken, its transcript could feed an encoding model. **The repository does list `stimuli/instructions.wav` (3.3 MB, git-annex pointer) and two `clouds` videos** (corrected by fact-check). The audio itself was not downloaded, so whether it is the full guided meditation is unknown. No transcript file is listed, and `events.tsv` files exist only for the EEG `task-series` recordings. One short stimulus may be underpowered. Data descriptor: Novelli et al., *Sci Data* 2026, doi:10.1038/s41597-026-07312-1 (from the dataset README).

### 12. Tests derived from consciousness theories

| Theory | LLM operationalisation | Result | Main weakness |
|---|---|---|---|
| Global workspace: broadcast | "J-space" of verbalisable directions ([Gurnee et al. 2026](https://transformer-circuits.pub/2026/workspace/index.html)) | Mid-layer band, few concepts at a time, causal effect on report [X] | Partly circular; selectivity fails to replicate on open models [01] |
| Global workspace: ignition | [Ignition Index](https://arxiv.org/abs/2608.05160): steepness of a sigmoid fitted to probe accuracy | Feedforward transformers 89% above state-space models; Huginn steeper over iterations (234.8) than depth (111.0) [R: README] | Probe-based; single author; very steep fits are poorly constrained (my view) |
| Recurrent processing | Compare looped-depth models across iterations | The Huginn comparison above; also [Wang & Reid](https://arxiv.org/abs/2609.01924) (J-lens on looped transformers) and [Lam-Muir](https://arxiv.org/abs/2608.03263) (ignition in a recurrent-depth reasoner), both via report 05, titles only | Ordinary LLMs recur only through tokens and cache |
| Higher-order | Neurofeedback: report and control one's own activations ([Ji-An et al., NeurIPS 2025](https://arxiv.org/abs/2505.13763)); [concept injection](https://transformer-circuits.pub/2025/introspection/index.html) | Works for some directions; low-dimensional "metacognitive space" [X] | A direct translation of a state may be merely a probe |
| IIT | Φ estimates | Null (section 8) | Theory excludes software |

An open-weight [J-lens replication](https://github.com/m9h/jacobian-lens) also reports running Dehaene and Naccache's proposed tests on OLMo-3, including ignition-like saturation (tiny samples, unreviewed; see report 05). Dehaene and Naccache accept a resemblance to workspace architecture but note that ignition remains to be shown, along with missing recurrence, body and episodic memory ([commentary PDF](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf); arXiv ID 2612.30393 **[UNVERIFIED]**, see report 05) [X].

Van Rooyen's ["cross-entropy audit"](https://arxiv.org/abs/2609.22300) makes a useful point: microvolts and activations share no unit, so tests should compare *held-out predictive scores of competing models* in each substrate, not raw values [X].

## Established vs contested vs speculative

**Established (within stated scope)**
- Middle-layer intrinsic-dimension peak, dependent on training.
- Entropy neurons regulate confidence through normalisation.
- Spontaneous LZ rises under several psychedelics in M/EEG; PCI does not under psilocybin.
- Unpaired PCI contrasts are invalid. This is arithmetic, not opinion.

**Contested**
- Synergistic core as *causally special*: the profile replicates in part (one replicator initially found no inverted-U), the ablation advantage varies from reversed to 5×, the maths effect is weak.
- Sign of synergy change under psychedelics; direction relative to criticality; whether LLM text has a true phase transition and where.
- Whether LLMs show ignition; whether brain-LLM alignment reflects language rather than word rate.

**Speculative or hype**
- Any scalar as a consciousness index for LLMs, including Φ approximations and hardware-error "correlates".
- Reading higher entropy, LZ or dimension as "expanded" processing. Noise or damage can raise all three.
- "Brain-like" from a shared inverted-U. Input- and output-adjacent parts of any layered system track external signals, which may suffice. The random-initialisation control reduces this worry but does not remove it.

**Hygiene warning.** Several key items are single-author or partly AI-generated 2026 preprints and repositories (Ignition Index, neural-shrimp, three-clocks, sleeping-llm). None of these is independently replicated that I could find.

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| Spearman(integrity, paired PCI): GPT-2 / Qwen 0.5B / Qwen 1.5B | −0.57 / −0.83 / −0.97 | sleeping-llm [R] |
| Synergistic / random ablation KL at 30% of heads | 0.54 to 5.2 (1.06 for Gemma-3-4B-it in marimeireles) | two reproductions [R] |
| RL on synergistic vs random heads | g ≈ 1.4 (n = 5 per arm) | 2601.06851 [R] |
| Per-prompt synergy reliability vs plain activations | 0.14 vs 0.64 | philkre [R] |
| Head synergy vs lag-1 autocorrelation | r = 0.97 | marimeireles [R] |
| Synergy atom as autocorrelation goes 0 → 0.8 (T = 100) | 0.003 → 0.70 nats | own calc |
| LZ/shuffle as AR coefficient goes 0 → 0.9 | 1.00 → 0.56 | own calc |
| Participation ratio of a 768-D isotropic cloud at 512 tokens | 306 | own calc |
| Batch layout changes text: chaotic vs periodic loops | 173/192 vs 7/192 | Jones 2026 [R] |
| Loop barrier, Pythia 70M → 1B | 3.0 → 4.8 | Farid 2026 [R] |
| Shuffled-label control on Ignition Index | 86.1 real vs 8.9 shuffled | Rahbar 2026 [R] |
| Prompted "trip", similarity to human reports | 0.156 → 0.548 | [Ben-Zion et al. 2026](https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1) [X] |

## Implications for the psychedelic-LLM programme

### A. Recommended battery

| # | Measure | Human psychedelic result to compare | Must also report |
|---|---|---|---|
| 1 | Temporal LZ of head/feature activity | Up (M/EEG), not specific | Phase-randomised ratio, autocorrelation |
| 2 | Paired perturbational response: extent, duration, LZ | PCI unchanged (psilocybin) | Zero-pulse check |
| 3 | Dimension: participation ratio plus nearest-neighbour | NGSC up | Matched tokens, outlier removal |
| 4 | Mid-to-peripheral coupling and modularity | Transmodal-unimodal coupling up | Fixed communities |
| 5 | ΦID balance with autocorrelation control | Unsettled | Raw and NuMIT |
| 6 | Loop-escape barrier or minimum steering norm | Control energy down | Coherence window |
| 7 | Trajectory curvature | Unknown (open) | Output entropy |
| 8 | Context decodability from trajectories | **Up** (Stoliker 2026) | Contiguous splits |

Next-token entropy, KL to baseline, and capability (factual recall, induction, reasoning) are mandatory covariates.

**Not recommended:** Φ, avalanche power laws as primary evidence, alpha-band or wave analogues.

### B. Protocol

1. **Calibrate first.** Run the battery on known perturbations: Gaussian noise, residual damping, sampling temperature, attention sharpening, random steering, head ablation, random weights. Build a table of signatures.
2. **Set the bar.** A "psychedelic-like" state needs a *pattern*: LZ up, perturbational response preserved, context decodability up, barrier down, capability mostly intact. Noise should fail on items 2 and 8, sharpening on item 1.
3. **Match dose by KL** on fixed text. Use a fine grid and sweep both ways.
4. **Run a 2×2 of state by text**: baseline and perturbed models each reading both models' text.
5. **Pre-register** estimator, normalisation, layers and direction. Too many published signs flip with normalisation.
6. **Treat prompts, not tokens, as samples.** Tokens are autocorrelated.

### C. Where the analogy breaks

- **There is no rest.** A transformer without input does nothing. Generation from a minimal prompt is the nearest case, and it is self-driven, not spontaneous.
- **The network is deterministic.** Variability comes from text and sampling, not intrinsic noise.
- **Flow is one-way** within a pass, so "top-down" must be redefined as parametric prior versus context.
- **No oscillations**, so spectral findings (alpha loss is among the most consistent M/EEG effects) have no counterpart.
- **No aftermath without weight change.** Durable effects need fine-tuning or persistent context.
- **Measure equality is not state equality.** Matching a brain's direction of change on eight statistics would show a shared dynamical signature, not experience.

## Repos, datasets and tools

All GitHub links passed `git ls-remote` on 2026-12-25. Licences appear only where seen.

**LLM-side**
- https://github.com/philkre/synergistic-cores : ΦID reproduction with reliability, text and tuning controls; best starting code
- https://github.com/marimeireles/rep-synergy-llm : second reproduction; documents the autocorrelation confound
- https://github.com/epilefelipe/sleeping-llm : lesions, paired PCI, public self-correction (MIT)
- https://github.com/maorfarid1/three-clocks : Lyapunov exponents, loop-escape barriers; runs on CPU
- https://github.com/tdj28/neural-shrimp : continuous feedback loop, steering × temperature maps
- https://github.com/saman-rahbar/ignition-index : ignition probing (code MIT, results CC-BY 4.0)
- https://github.com/DavyMorgan/llm-graph-probing : neuron correlation graphs
- https://github.com/bpwu1/confidence-regulation-neurons : entropy neurons
- https://github.com/BKHMSI/llm-localization : language-network localiser for LLM units
- https://github.com/seal-rg/recurrent-pretraining : recurrent-depth language model code (Huginn family)
- https://github.com/teddy4445/can_llm_get_high : prompted-trip study (MIT)
- https://github.com/ml-jku/hopfield-layers and https://github.com/bhoov/energy-transformer-jax : energy-based attention
- https://github.com/TransformerLensOrg/TransformerLens and https://github.com/ndif-team/nnsight : hooks and interventions

**Measure libraries**
- https://github.com/Imperial-MIND-lab/integrated-info-decomp : ΦID in Python (BSD-3)
- https://github.com/pmediano/PhiID : original ΦID code (BSD-3)
- https://github.com/alberto-liardi/NuMIT : null-model normalisation (BSD-3, per report 08)
- https://github.com/jnobyrne/edgeofpy : avalanches, 0-1 chaos test, distance to criticality (Apache-2.0)
- https://github.com/renzocom/PCIst : fast PCI variant (GPL-3.0)
- https://github.com/raphaelvallat/antropy : entropy and LZ functions
- https://github.com/pmediano/EntRate : entropy-rate estimation code
- https://github.com/anders-s-olsen/CopBET : fMRI entropy metrics
- https://github.com/scikit-learn-contrib/scikit-dimension and https://github.com/sissa-data-science/DADApy : intrinsic dimension
- https://github.com/MICA-MNI/BrainSpace : cortical gradients
- https://github.com/aestrivex/bctpy : graph metrics
- https://github.com/wmayner/pyphi : exact Φ for tiny systems

**Datasets**
- https://github.com/OpenNeuroDatasets/ds006110 : PsiConnect, 62 people, fMRI and EEG (CC0)
- https://github.com/OpenNeuroDatasets/ds006072 : psilocybin precision mapping (CC0, per report 06)
- https://github.com/OpenNeuroDatasets/ds003059 : LSD fMRI, 15 usable people (CC0, per report 06)

## Open questions / gaps nobody has filled (as of Dec 2026)

"Nobody" means not found in my searches, which were cut short. The fact-check could not run web searches either, so **no gap below is safe to claim as novel without a fresh literature search.**

1. A shared battery computed with one code path on open psychedelic brain data *and* LLM activations.
2. Any encoding model using LLM features on psychedelic-state recordings.
3. An LLM intervention that raises spontaneous complexity while preserving perturbational response and capability.
4. A PCI variant that falls when a transformer is damaged, i.e. one with basic construct validity. (`PCI_dir` in sleeping-llm falls under identity-freeze but rises under damping; section 3.)
5. The synergistic core measured with autocorrelation-matched nulls and NuMIT.
6. ΦID on MLP neurons or SAE features, not head norms.
7. Trajectory curvature under psychedelics.
8. Intrinsic timescales under psychedelics set against LLM layers. (Layer-wise LLM timescales have prior work; see section 10.)
9. Avalanche statistics on transformer activations with correct nulls (provisional).
10. Hysteresis and bifurcation maps for steering in ordinary sampled generation *beyond one small model*. An exploratory version exists (neural-shrimp dialogue draft, Qwen2.5-0.5B; section 6), so do not claim novelty for hysteresis itself.

## Related LLM perturbation work added by the fact-check

These change what counts as a new experiment. Details are in reports 11 and 12; only the READMEs were re-opened here, unless noted.

- https://github.com/UKGovernmentBEIS/llm-self-steering : 40 "drug" steering vectors on Qwen3-8B and 32B, with dose choice and capability tasks.
- https://github.com/nhasseilyas2-jpg/LLM-Drug : dose curves with baseline, placebo and a seed noise floor on local models.
- https://github.com/l0d0v1c/psychedelicLLM : mid-layer noise in a 3B model, framed on the entropic-brain idea. Report 11 found its "entropy" is not output entropy.
- https://github.com/m9h/jacobian-lens : open-weight workspace replication with controls and ignition tests.

## Sources

**LLM and ANN**
- Urbina-Rodriguez et al. 2026, synergistic core: https://arxiv.org/abs/2601.06851
- Gurnee et al. 2026, global workspace: https://transformer-circuits.pub/2026/workspace/index.html and https://arxiv.org/abs/2607.15495
- Dehaene & Naccache 2026, commentary: https://arxiv.org/abs/2612.30393
- Rahbar 2026, Ignition Index: https://arxiv.org/abs/2608.05160
- Jones 2026, chaos in feedback: https://arxiv.org/abs/2610.31692
- Farid 2026, three clocks: https://arxiv.org/abs/2611.21983
- Jaca et al. 2026, chaos in reason: https://arxiv.org/abs/2607.27805
- Recurrent Self-Attention Dynamics 2025: https://arxiv.org/abs/2505.19458
- Nakaishi et al. 2024: https://arxiv.org/abs/2406.05335
- States of LLM-generated texts 2025: https://arxiv.org/abs/2503.06330
- Zhang et al. 2025, edge of chaos training: https://arxiv.org/abs/2410.02536
- Cheng et al. 2025, intrinsic dimension: https://arxiv.org/abs/2405.15471
- Attention sinks and compression valleys 2025: https://arxiv.org/abs/2510.06477
- Stolfo et al. 2024, entropy neurons: https://arxiv.org/abs/2406.16254
- Zheng et al. 2025, graph probing: https://arxiv.org/abs/2506.01042
- Geshkovski et al. 2024, metastability: https://arxiv.org/abs/2410.06833
- Hosseini & Fedorenko 2023: https://arxiv.org/abs/2311.04930
- King et al. 2026, curvature: https://arxiv.org/abs/2604.23985
- Xu & Tang 2025: https://2025.ccneuro.org/abstract_pdf/Xu_2025_Temporal_Straightening_Predictive_Mechanism_Human_Language.pdf
- Park et al. 2025: https://arxiv.org/abs/2501.00070 ; critique: https://iclr.cc/virtual/2026/poster/10012124
- Ramsauer et al. 2020: https://arxiv.org/abs/2008.02217 ; Hoover et al. 2023: https://arxiv.org/abs/2302.07253
- Li 2025, IIT on LLMs: https://arxiv.org/abs/2506.22516
- Findlay et al. 2024: https://arxiv.org/abs/2412.04571
- Ji-An et al. 2025: https://arxiv.org/abs/2505.13763
- Lindsey 2025, introspection: https://transformer-circuits.pub/2025/introspection/index.html
- van Rooyen 2026, cross-entropy audit: https://arxiv.org/abs/2609.22300
- Salvi & Wolfson 2026: https://arxiv.org/abs/2608.28824
- Ben-Zion et al. 2026: https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1

**Brain and psychedelics**
- Schartner et al. 2017: https://www.nature.com/articles/srep46421
- Timmermann et al. 2019: https://www.nature.com/articles/s41598-019-51974-4
- Mediano et al. 2024: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10853937/
- Ort et al. 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373
- Ketamine PCI: https://pmc.ncbi.nlm.nih.gov/articles/PMC7682856/
- Simulated 5-HT2A activation 2026: https://www.nature.com/articles/s41598-026-67805-2
- McCulloch et al.: https://www.medrxiv.org/content/10.1101/2023.07.03.23292164v3.full
- Psychedelics vs psychostimulants 2026: https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1.full
- Naturalistic users 2026: https://www.biorxiv.org/content/10.64898/2026.03.30.711922v1.full
- Stoliker et al. 2026: https://www.nature.com/articles/s41586-026-10910-z
- Girn et al. 2026 mega-analysis: https://www.nature.com/articles/s41591-026-04287-9
- Girn et al., gradients: https://www.biorxiv.org/content/10.1101/2020.05.01.072314.full.pdf
- DMT and criticality 2025: https://www.biorxiv.org/content/10.1101/2025.02.08.636868v1.full
- Singleton et al. 2022: https://www.nature.com/articles/s41467-022-33578-1
- Alamia et al. 2020: https://elifesciences.org/articles/59784
- Liardi et al. 2025, NuMIT: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12614810/
- Psychedelics restructure information 2026: https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full
- Psychedelics restructure the global workspace 2026: https://www.biorxiv.org/content/10.64898/2026.09.28.755172v1
- edgeofpy 2026: https://arxiv.org/abs/2612.31634
- Timescales in ventral-stream models: https://journals.plos.org/ploscompbiol/article?id=10.1371%2Fjournal.pcbi.1014653

**Brain-LLM alignment**
- Schrimpf et al. 2021: https://web.mit.edu/evlab/assets/papers/Schrimpf_et_al_2021_PNAS.pdf
- Caucheteux et al. 2023: https://www.nature.com/articles/s41562-022-01516-2
- Goldstein et al. 2025: https://www.nature.com/articles/s41467-025-65518-0
- Hadidi, Feghhi et al.: https://pmc.ncbi.nlm.nih.gov/articles/PMC13324000/

## Verification log (independent fact-check)

Date 2026-12-25. **Limits:** web search was exhausted and arxiv.org and nature.com did not resolve, so checks used GitHub repositories, local project files and re-computation. Paper claims not mirrored on GitHub could not be verified. All 31 GitHub links in the report answered `git ls-remote`; none removed.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Paired PCI Spearman −0.57 / −0.83 / −0.97; interpretation retracted | confirmed (outlier Qwen3-4B added) | https://github.com/epilefelipe/sleeping-llm/blob/main/docs/METRIC_REFRAME.md |
| 2 | Unpaired contrast gives response to zero pulse; transformers ≥ 5 hook trap | confirmed | https://github.com/epilefelipe/sleeping-llm/blob/main/docs/REPORT_EXP17_23.md |
| 3 | No PCI variant falls under damage | softened: `PCI_dir` falls under one damage type | https://github.com/epilefelipe/sleeping-llm/blob/main/docs/EXPERIMENT_06_REPORT.md |
| 4 | Synergistic-core method, profile, RL g ≈ 1.4 / 5.0, n = 5, L2-norm caveat, MATH 28% vs 44% | confirmed against v1 PDF (copy in replication repo) | https://github.com/marimeireles/rep-synergy-llm |
| 5 | philkre ratios 2.6 / 5.2, MATH 52.0 vs 56.4, 0.14 vs 0.64, text vs weights ρ table | confirmed (README; not re-run) | https://github.com/philkre/synergistic-cores |
| 6 | "Five of six runs at 1.2–5.2×" | **corrected**: omitted Gemma-3-4B-it at 1.06; strong dependence on fraction and pipeline | https://github.com/marimeireles/rep-synergy-llm/tree/main/results/ablation |
| 7 | Head synergy vs autocorrelation r = 0.97; syn–red r ≈ 0.9 | confirmed as the repo's statement (not recomputed) | https://github.com/marimeireles/rep-synergy-llm/blob/main/INVESTIGATION_PLAN.md |
| 8 | Own calc: ΦID synergy rises with autocorrelation | confirmed with `phyid`; coupling setting was missing | https://github.com/Imperial-MIND-lab/integrated-info-decomp |
| 9 | Own calc: LZ table and noise 0.57 → 0.80 | confirmed by re-computation | local numpy |
| 10 | Own calc: participation-ratio table | confirmed (108.7 / 307 / 702) | local numpy |
| 11 | GPT-2-medium pilot: PR 6.6 → 38.7, entropy 3.8 → 6.2, recall 0 | confirmed (nuance added) | `consciousness-research/pilot/results/pilot0_gpt2-medium.log` |
| 12 | Jones: 0.5B–72B, 173/192 vs 7/192 | confirmed (README; arXiv page not opened) | https://github.com/tdj28/neural-shrimp |
| 13 | Farid: correlation 0.997, barrier 3.0 → 4.8, window 0.7–0.9, Lyapunov values | confirmed (README and JSON); "by construction" caveat added | https://github.com/maorfarid1/three-clocks |
| 14 | Ignition Index 89%, 234.8 vs 111.0, 86.1 vs 8.9, licences | confirmed (README; its citation block is anonymous) | https://github.com/saman-rahbar/ignition-index |
| 15 | PsiConnect: 62 people, 19 mg, four conditions, CC0; Stoliker in *Nature* 2026 | confirmed | https://github.com/OpenNeuroDatasets/ds006110 |
| 16 | PsiConnect audio release not confirmed | **corrected**: `stimuli/instructions.wav` is listed | same |
| 17 | ds006072, ds003059 are CC0 | confirmed (usable-subject count not checked) | https://github.com/OpenNeuroDatasets/ds003059 |
| 18 | Licences: phyid, PhiID, NuMIT (BSD-3), edgeofpy (Apache-2.0), PCIst (GPL-3.0), sleeping-llm and can_llm_get_high (MIT) | confirmed | LICENSE files in each repo |
| 19 | DCC biased upward with few avalanches | confirmed in source; arXiv 2612.31634 could not verify | https://github.com/jnobyrne/edgeofpy |
| 20 | Gap 10: no hysteresis map in sampled generation | **corrected**: exploratory one exists | https://github.com/tdj28/neural-shrimp/blob/main/paper/dialogue/dialogue-study-draft.tex |
| 21 | Gap 8: no LLM layer timescale study | **corrected** from background knowledge; not re-verified | none opened |
| 22 | Gaps 5 and 6: no NuMIT / matched-null or MLP ΦID work | not found in the two replication repos; the source paper lists MLPs as future work. Wider literature not searched | https://github.com/marimeireles/rep-synergy-llm |
| 23 | Gaps 1, 2, 3, 7, 9; "no LZ on LLM hidden states"; "no rich-club analysis" | could not verify (no search) | – |
| 24 | Dehaene & Naccache "ignition remains to be fully demonstrated"; arXiv 2612.30393 | could not verify the wording or the ID | report 05 |
| 25 | All psychedelic-neuroscience results (LZ, PCI, ΦID/NuMIT, the two 2026 bioRxiv preprints, mega-analysis, criticality, waves, gradients) | could not verify against primary sources; some agree with sibling reports, which is not independent evidence | – |
| 26 | LLM papers not on GitHub (Li 2025, graph probing "130%", trajectory curvature, Hadidi/Feghhi, van Rooyen, Salvi & Wolfson, Ben-Zion numbers) | could not verify | – |

**Priority for a later pass with search:** claims 23–26, and the novelty of gaps 1–10.
