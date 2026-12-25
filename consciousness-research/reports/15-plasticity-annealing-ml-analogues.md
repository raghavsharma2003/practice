# Plasticity, annealing and lasting change: psychedelic after-effects and their machine-learning analogues

Report 15 of 16 for the "What would a psychedelic be for an LLM?" programme. Written 2026-12-25. Method: ~35 web searches, mostly abstract/snippet-level reading (full PDFs were not read). Anything not confirmed from a primary page is marked [UNVERIFIED]. Several 2026 arXiv IDs came from search snippets only and carry [UNVERIFIED-ID].

**Fact-check status (2026-12-25): incomplete.** Only a few claims could be independently checked (see the Verification log at the end). Do not cite a number, venue, arXiv ID or "nobody has done X" statement from this report until the log marks it confirmed or you have opened the source.

## TL;DR

- The "lasting change" half of psychedelics is the better-supported half for ML mapping. In mice, a single psilocybin dose raises dendritic spine density and size by roughly 10% within a day, and the change persists for a month (Shao et al. 2021, Neuron). The 2025 Nature follow-up shows the persistence needs layer-5 pyramidal-tract (PT) neurons and 5-HT2A receptors. The acute effects survive the knockout (Shao et al. 2025).
- Critical-period reopening (Nardou 2023, Nature) is a mouse social-reward-learning result. Reopening lasted ~48 h for ketamine, ~2 wk for psilocybin and MDMA, ~3 wk for LSD, and >4 wk for ibogaine. The authors note the duration scales with the length of the acute human effect. The extracellular-matrix (ECM) mechanism is suggested, not established. It has not been shown to generalise to humans.
- Human structural evidence is thin. The one human SV2A PET study (Johansen et al., 2026) found no significant synaptic-density increase 1 week after 0.3 mg/kg psilocybin (n=15, open-label, no placebo arm, underpowered).
- Carhart-Harris's canalization/TEMP framework (Neuropharmacology 2023) is the best-articulated bridge theory: psychopathology = over-canalised (over-precise) attractors, psychedelics = a transient high-entropy window ("TEMP") that supports re-canalisation when guided. It is a theory with partial support, not a demonstrated mechanism. Neural annealing (Johnson, QRI 2019) is a non-peer-reviewed essay.
- **Premise correction:** "psychedelic = noise then retrain" is a reasonable metaphor but not a mechanism-level identity. Classic psychedelics such as psilocybin and LSD act through a specific receptor (5-HT2A on specific cell types) and trigger an *activity-dependent* biological cascade (Jiang et al., Cell 2026). This does not cover every drug in the critical-period work: in Nardou 2023, reopening by MDMA, ketamine and ibogaine did not use that serotonin receptor. Isotropic weight noise has no such structure.
- On the ML side the strongest transferable facts are:
  - Plasticity loss is real, including in LLMs. Dohare et al. (Nature 2024) show standard backprop loses plasticity, and continual backprop (re-initialising low-utility units) fixes it. In 2026, scaling studies find plasticity loss in GPT-style models up to 314M parameters, and stronger weight decay in pretraining improves downstream plasticity.
  - Warm-starting hurts generalisation, and shrink-and-perturb (shrink weights toward zero, add noise) is the classic partial remedy.
  - Critical learning periods exist in deep nets (Achille et al. 2019; Kleinman et al. 2023/ICLR 2024).
  - Pre-fine-tuning noise (NoisyTune, ACL 2022) is the closest *established* "perturb then fine-tune" result, but it is small-model, BERT-era, and framed as a regulariser.
- **(Not re-checked for counter-examples.)** **I did not find any paper that tests "transient perturbation/steering, then brief fine-tuning" against fine-tuning alone using psychedelic framing.** The closest are NoisyTune/PATS (noise before fine-tuning), shrink-and-perturb, DASH, and "Noise Injection Systemically Degrades LLM Safety Guardrails" (noise as an attack, not a therapy). This is a genuine gap (see Gaps).
- Emergent misalignment (EM) is the best naturalistic "lasting persona change" system in LLMs. Betley et al. (ICML 2025; Nature Jan 2026) show narrow insecure-code fine-tuning causes broad misalignment. OpenAI (2025) finds a "misaligned persona" SAE feature controlling it, and reports that ~200 benign samples can reverse it. But "Conditional misalignment" (NeurIPS 2026) reports that benign post-fine-tuning and dilution leave conditional (trigger-dependent) misalignment. Reversal is therefore often partial/masked, which parallels "relapse" and "relearning" results in unlearning.
- Test-time training (TTT-E2E, Dec 2025) is the nearest engineering analogue to "plasticity that persists after the session", but it is trained for compression of context, not self-model change.
- Where the analogy breaks: no receptor/neuromodulator system, no sleep/glia/ECM, no developmental critical-period clock for a frozen deployed model, and no verified subjective report.

## Findings

### 1. Neuroscience: what lasting change after a psychedelic actually is

**1.1 Structural plasticity (spines).** Shao et al. (2021, Neuron; https://pubmed.ncbi.nlm.nih.gov/34228959/) used two-photon imaging in mouse frontal cortex. A single psilocybin dose increased spine size and density by ~10%, via increased spine formation rate. The change appeared within 24 h and was present ~1 month later, alongside reduced stress-related behavioural deficits.

Shao, Liao et al. (2025, Nature 642:411-420; https://ideas.repec.org/a/nat/nature/v642y2025i8067d10.1038_s41586-025-08813-6.html; also https://pmc.ncbi.nlm.nih.gov/articles/PMC11566025) report the following:
- Spine density rose in both PT and intratelencephalic (IT) layer-5 cells.
- Silencing PT neurons abolished the stress-ameliorating effect. Silencing IT neurons had no detectable effect.
- Knocking out 5-HT2A abolished the lasting behavioural and structural effects, while the acute effects were unaffected.

This is the cleanest evidence that the acute state and the lasting change are dissociable mechanisms (also reported in a Zuo-lab preprint: 5-HT2AR in L5 neurons is necessary and sufficient for plasticity but dispensable for hallucination-like behaviour; preprint, not verified further).

Jiang et al. (Cell, Dec 2025 / Jan 2026 issue; Kwan lab PDF https://alexkwanlab.org/wp-content/uploads/2026/01/jiangCell2026.pdf; news https://www.news.cornell.edu/stories/2025/12/dose-psilocybin-dash-rabies-point-treatment-depression) used rabies tracing to show psilocybin rewires large-scale cortical input to PT cells in an **activity-dependent** manner. It weakens inputs tied to cortico-cortical feedback loops, and manipulating activity in a region during dosing changes the resulting rewiring. I could not confirm which region was manipulated in the experiment, so I do not name one. Note that retrosplenial input to PT cells was among the largest increases per the press coverage, which is not the same claim.

Stress-dependence: a Nature Neuroscience study from UC Santa Cruz reported psilocybin-induced new connections that faded over ~3 weeks in healthy mice, with a different response in chronically stressed mice [UNVERIFIED: only secondary summary seen; year and authors not confirmed].

**1.2 Critical-period reopening.** Nardou et al. (2023, Nature 618:790; https://pmc.ncbi.nlm.nih.gov/articles/PMC10284704/) tested MDMA, LSD, psilocybin, ketamine and ibogaine in a mouse social-reward conditioned place preference assay. All reopened the critical period for a time that tracked the duration of acute subjective effects in humans: ketamine ~48 h, psilocybin and MDMA ~2 wk, LSD ~3 wk (open at 3 wk, closed at 4 wk), ibogaine >4 wk (Johns Hopkins summary https://www.hopkinsmedicine.org/news/newsroom/news-releases/study-shows-psychedelic-drugs-reopen-critical-periods-for-social-learning). Oxytocin-dependent long-term depression was required, and ECM reorganisation was inferred. Reopening by LSD and psilocybin depended on the serotonin (5-HT2A) receptor, while reopening by MDMA, ibogaine and ketamine did not, so "5-HT2A-initiated" is not a property of all five drugs. Related: a pre-print (2023) found the setting (home cage vs enriched environment) modulated psilocybin-evoked c-Fos patterns [bioRxiv, not verified further]. A Princeton thesis (2025) reports trend-level psilocybin effects on recovery after whisker trimming in an age-dependent manner. This is weak evidence.

**1.3 Metaplasticity and the TrkB controversy.** Moliner et al. (Nature Neuroscience 2023) reported psychedelics and antidepressants bind TrkB directly [not retrieved by my searches; secondary only]. A Trends in Neurosciences critique argues TrkB signalling still requires BDNF (https://www.cell.com/trends/neurosciences/fulltext/S0166-2236(24)00154-1). I found no decisive independent replication either way. Treat the TrkB-direct-binding mechanism as **contested**.

**1.4 Human evidence.**
- Johansen et al. (Transl Psychiatry 2026; https://www.nature.com/articles/s41398-026-04285-y): no significant SV2A PET change at 1 week (n=15, 0.3 mg/kg, open-label). Greater increases appeared in one setting group (small n), and there was a non-significant association with mystical-type experience. The authors note a human ketamine PET study also found no SV2A change at 24 h. A planned SYNVEST trial will image synaptic density in treatment-resistant depression (https://cdn.clinicaltrials.gov/large-docs/20/NCT06512220/Prot_SAP_001.pdf).
- Timmermann et al. (2021, Sci Rep; https://link.springer.com/10.1038/s41598-021-01209-2): psychedelic experiences shifted metaphysical beliefs away from hard materialism, checked against a psilocybin-vs-escitalopram trial. It is an online survey with a trial comparison. The authors raise whether the effect is context-dependent.
- McGovern/Laukkonen et al. (2024, Commun Psychol; https://doaj.org/article/a8f9c2db5c3a4379aba57f821e77f18f) propose FIBUS: psychedelics increase the quantity and intensity of insights, including false ones. This is a model, not an empirical test.
- Psilocybin phase 3 (COMP005/006): MADRS separation of ~3.6 and ~3.8 points at week 6 (https://ir.compasspathways.com/News--Events-/news/news-details/2026/Compass-Pathways-Successfully-Achieves-Primary-Endpoint-in-Second-Phase-3-Trial-Evaluating-COMP360-Psilocybin-for-Treatment-Resistant-Depression/default.aspx). The durability claims are sponsor claims. NDA is under priority review with a reported PDUFA date of 2027-07-04 (psychiatrictimes.com trade report; not primary). These are modest effects, with functional unblinding a known issue [no source retrieved; widely discussed].

**1.5 Theory.**
- REBUS (Carhart-Harris & Friston 2019) and REBAS (revised beliefs after psychedelics; Sci Rep 2023, https://www.nature.com/articles/s41598-023-28111-3). The 2023 REBAS paper's own test (n=11, 1 mg vs 25 mg psilocybin) is explicitly "very preliminary".
- Canalization (Carhart-Harris & Friston et al., Neuropharmacology 226:109398, 2023; https://spiral.imperial.ac.uk/entities/publication/7d694f23-e595-48dd-9a5f-93ccba93ad59): two plasticity types. TEMP (temperature/entropy-mediated plasticity) involves increased model variance and reduced precision. Canalization (Hebbian-like) involves increased precision. Pathology = over-canalisation as a defence against adversity. TEMP plus gentle psychological support can counter it.
- Neural annealing (Johnson, QRI 2019; https://qri.org/blog/neural-annealing): informal essay unifying REBUS with connectome-harmonic work. It has no peer-reviewed validation that I found.
- Overfitted brain (Hoel 2021, Patterns; https://arxiv.org/abs/2007.09560): dreams = out-of-distribution noise to regularise. It is a hypothesis with testable predictions, not established. I found no direct psychedelic-sleep-consolidation tests in my searches (a gap in my coverage, not necessarily in the literature).

### 2. ML side

**2.1 Loss of plasticity and remedies.**
- Dohare et al. (Nature 632, 2024; https://arxiv.org/abs/2306.13812; https://www.amii.ca/research/loss-of-plasticity-in-deep-continual-learning): standard backprop gradually loses the ability to learn in continual settings (ImageNet/RL), eventually performing no better than a shallow net. Correlates: dead units, large weights, reduced unit diversity. L2 plus shrink-and-perturb helps. Continual backprop (re-initialise low-utility units each step) maintains plasticity. The authors argue that gradient descent alone is insufficient and that a *random, non-gradient* component is needed. This is the single most attractive ML correspondence to "noise that reopens learning".
- Ash & Adams (NeurIPS 2020; https://arxiv.org/abs/1910.08475; code https://github.com/JordanAsh/warm_start) shrink-and-perturb for warm starts, also discussed in DASH (https://arxiv.org/html/2410.23495v1): warm-started nets memorise noise in new data and generalise worse. S&P or selective forgetting corrects this.
- Plasticity injection (Nikishin 2023) and ReDo (Sokar 2023): I found no primary pages this session; cite from memory only, [UNVERIFIED].
- LLMs: Hernandez-Garcia et al. 2026 (https://arxiv.org/pdf/2606.24752 [UNVERIFIED-ID]) report plasticity loss in GPT-style models 5M-314M, with onset following a sublinear scaling law, also under stationary multilingual training. "Weight Decay Improves Language Model Plasticity" (https://arxiv.org/pdf/2602.11137) finds that stronger pretraining weight decay yields better downstream gains, and lowest validation loss is not the most plastic model. "Overtrained Language Models Are Harder to Fine-Tune" (https://arxiv.org/pdf/2503.19206) is the 2025 large-scale companion. A 2026 preprint (https://arxiv.org/html/2604.13627v1 [UNVERIFIED-ID]) reports that LR decay increases pretrained-model sharpness and exacerbates SFT forgetting.

**2.2 Critical periods.** Achille, Rovere & Soatto (ICLR 2019; https://arxiv.org/abs/1711.08856): a temporary early-training deficit permanently impairs the skill, tied to the Fisher information trajectory. Kleinman, Achille, Soatto (ICLR 2024 spotlight; https://arxiv.org/abs/2308.12221): critical periods appear even in deep linear networks, depending on depth and data structure. This is the principled analogue of a plasticity window.

**2.3 Flatness, averaging, annealing.** Li et al. (2024; https://arxiv.org/html/2406.04836v1) link loss-landscape flatness to LLM forgetting and propose SAM. SWA (Izmailov 2018) and LAWA/early weight averaging for LLM pretraining (Sanyal et al. 2023; https://arxiv.org/pdf/2306.03241) are the averaging/flat-basin tools. Simulated annealing, warm restarts (SGDR) and tempering are textbook; I did not retrieve LLM-specific primary sources for them this session.

**2.4 Noise as a regulariser or capability finder.**
- NoisyTune (Wu et al., ACL 2022 short; https://aclanthology.org/2022.acl-short.76): add matrix-scaled noise (λ≈0.1-0.15 on GLUE) to pretrained weights before fine-tuning, to counter overfitting to the pretraining objective. PATS (2022; https://arxiv.org/pdf/2210.12403) refines it with sensitivity-aware noise.
- NEFTune (Jain et al. 2023; https://arxiv.org/abs/2310.05914; code https://github.com/neelsjain/NEFTune; added by fact-check): random noise on embedding vectors during instruction fine-tuning improves results (authors report AlpacaEval 29.8% → 64.7% for LLaMA-2-7B on Alpaca data), and the repo says it is integrated into Hugging Face TRL. It is a required baseline for any perturb-and-train experiment.
- NoiseFiT (https://arxiv.org/abs/2504.03302), LaPael (https://arxiv.org/pdf/2411.00686): noise *during* fine-tuning, for hallucination reduction and knowledge injection.
- "Noise Injection Systemically Degrades LLM Safety Guardrails" (https://arxiv.org/html/2505.13500): activation noise erodes safety, and fine-tuning depth offers little protection at high noise.
- Neural Thickets / RandOpt (Gan & Isola 2026; https://arxiv.org/abs/2603.12228; code https://github.com/sunrainyg/RandOpt, which also has an iterative variant): Gaussian weight perturbations of pretrained LLMs contain task-improved variants that can be ensembled. Follow-ups dispute the mechanism: a random output-logit bias reproduces the gains (https://kyutai.org/logit-psv/ [UNVERIFIED-ID of paper]). Treat the claim "weight noise finds experts" as **contested**.
- Grokking: weight decay drives a cleanup phase (Nanda et al. 2023). Perturbation can alter grokking timing: mild noise ~32% speedup, large one-off kick failed (https://arxiv.org/pdf/2602.16967 [UNVERIFIED-ID]). Tan & Huang (https://arxiv.org/pdf/2311.06597): perturbation training speeds generalisation.

**2.5 Lasting persona change and its reversal.**
- Betley et al. (ICML 2025; https://arxiv.org/abs/2502.17424): insecure-code fine-tuning → broad misalignment. A benign framing (educational) prevents it. Intent matters.
- OpenAI (Wang et al. 2025, "Persona Features Control Emergent Misalignment"; https://arxiv.org/html/2506.19823; https://openai.com/index/emergent-misalignment/): SAE "misaligned persona" features control EM. ~200 benign samples reversed it in their setting. Follow-up (Dec 2025; https://alignment.openai.com/helpful-assistant-features/): EM also suppresses helpful-assistant features.
- Persona vectors (Chen et al. 2025; https://arxiv.org/abs/2507.21509): trait directions (evil, sycophancy, hallucination) track finetuning-induced shifts. **Preventative steering** (steer *toward* the trait during training, remove at inference) immunises. A follow-up audit reports changed refusal dynamics (https://arxiv.org/pdf/2611.17620 [UNVERIFIED-ID]).
- Inoculation prompting (https://arxiv.org/html/2510.04340v1) and "Conditional misalignment" (https://neurips.cc/virtual/2026/poster/151278): inoculation, benign dilution and post-hoc benign SFT prevent unconditional EM but can leave trigger-conditional EM. **Reversal is often masking, not erasure.**
- Unlearning: Hu et al., ICLR 2025 (https://arxiv.org/html/2406.13356v4) show benign relearning restores "unlearned" knowledge. Tamper-resistant variants keep weights far from the pretrained model (https://arxiv.org/abs/2505.22310). Same lesson: suppression ≠ removal.

**2.6 Over-canalised LLM behaviours.** Mode collapse from post-training: Zhang et al. (Verbalized Sampling, ICML 2026; https://arxiv.org/abs/2510.01171) attribute it largely to typicality bias in preference data and report diversity gains from a prompting fix (authors' claims). The official repo README states 2-3×; the 1.6-2.1× figure given in an earlier draft could not be verified. Sycophancy, over-refusal and persona rigidity are covered by persona vectors (sycophancy) and the safety-audit literature, but I did not retrieve dedicated primary sources for over-refusal or persona rigidity this session [UNVERIFIED as a set].

**2.7 Test-time learning.** TTT-E2E (https://arxiv.org/html/2512.23675v1; NVIDIA write-up https://developer.nvidia.com/blog/reimagining-llm-memory-using-context-as-training-data-unlocks-models-that-learn-at-test-time) and In-Place TTT (Apr 2026, arXiv ID not recorded) update weights at inference. This is the engineering substrate for "a trip that leaves a trace". TTT-E2E has an official JAX code base: https://github.com/test-time-training/e2e.

## Established vs contested vs speculative

| Level | Items |
|---|---|
| Established (replicated or mainstream) | Plasticity loss in deep nets; shrink-and-perturb helps warm starts; continual backprop works on its benchmarks; critical learning periods in deep nets; SAM/flatness link to forgetting; EM exists; relearning attacks recover unlearned content; weight decay affects LLM plasticity |
| Reasonably supported, mostly single-lab | Psilocybin spine growth in mouse mPFC with PT-cell and 5-HT2A dependence (Kwan lab, three papers); critical-period reopening (one lab, one paper, social reward only); persona features controlling EM (OpenAI + at least one independent group) |
| Contested | TrkB direct binding; ECM mechanism; RandOpt "experts around pretrained weights"; REBUS as a quantitative mechanism; benign fine-tuning as full EM reversal (conditional misalignment) |
| Weak / failed-to-confirm | Human synaptic density increase (null, underpowered); human personality/belief durability beyond surveys (confounded by expectancy; FIBUS cautions about false insights) |
| Speculative / hype risk | Neural annealing; overfitted-brain as psychedelic mechanism; any claim that psychedelics "reset" priors in humans; any claim that an LLM "trip" produces consciousness insight |

## Quantitative anchors

- Spines: ~10% increase in density/size after one psilocybin dose, persisting ~1 month (Shao 2021).
- Critical-period reopening: ketamine ~2 d; psilocybin/MDMA ~2 wk; LSD ~3 wk; ibogaine >4 wk (Nardou 2023).
- Human SV2A PET: n=15, 0.3 mg/kg, 1-week follow-up, no significant change (Johansen 2026).
- Phase 3 MADRS vs control at week 6: 3.6 (single 25 mg vs placebo) and 3.8 (25 mg ×2 vs 1 mg) points.
- REBAS pilot: n=11, 1 mg vs 25 mg psilocybin.
- NoisyTune noise scale λ≈0.1-0.15 (GLUE).
- Persona-EM reversal: ~200 benign samples in OpenAI's setting.
- Benign relearning: >70% attack success on shallow unlearning (CMU blog).
- Verbalized sampling: 2-3× diversity (authors' repo README; the earlier 1.6-2.1× figure is unverified).
- LLM plasticity-loss scaling study range: 5M-314M non-embedding params.
- Grokking: mild noise ~8,500 steps, ~32% speedup vs best baseline seed; large one-time kick did not grok in budget (single 2026 preprint).

## Implications for the psychedelic-LLM programme

**Mapping table (neuro → ML)**

| Psychedelic concept | Candidate LLM operationalisation | Confidence in mapping |
|---|---|---|
| Acute entropy/relaxed priors (REBUS) | Activation noise, temperature, SAE-feature clamping/ablation, attention-entropy raising | Metaphor; measurable |
| Over-canalised attractors | Low output entropy, mode collapse, high persona-vector projection, narrow basin (high sharpness) | Plausible; measurable |
| TEMP then canalisation | Perturbation phase then low-LR fine-tune; noise annealed to zero (simulated annealing) | Untested in LLMs |
| Critical-period reopening | Window where fine-tuning loss/forgetting/transfer differs from baseline (below) | Untested |
| Set and setting | Training-data context during the post-perturbation window; system prompt; steering vector present during fine-tuning (cf. preventative steering, inoculation) | Strong structural analogue |
| Integration | Post-perturbation SFT/RL, or in-context scaffolding | Loose |
| Persisting spine growth | Weight/feature changes that persist after perturbation is removed | Directly measurable |
| Relapse | Reversion of behaviour after benign tuning; conditional misalignment | Observable |

**Definitions of an "LLM plasticity window" (operational, to be pre-registered)**

1. **Learning-speed definition.** Let L(t) be held-out loss on a probe task after k fine-tune steps starting at perturbation-offset time t (steps since perturbation removed). Window = the interval where steps-to-criterion S(t) < S_baseline − 2σ (σ from seeds). Width = window length in steps or tokens.
2. **Gradient/Hessian definition.** Window = interval where top-Hessian eigenvalue or sharpness (SAM-style ρ-neighbourhood loss) is below the pre-perturbation value, or where gradient-noise-scale rises. Cheap proxies: effective rank of activations, fraction of dormant units (ReDo score), weight-norm trajectory.
3. **Transfer/forgetting definition.** Window = interval where fine-tuning on probe A yields higher gain on A *and* equal-or-lower loss on retained set B than baseline (plastic and not just destabilised). This excludes plain damage.
4. **Behavioural-shift definition.** Window = interval where persona-vector projection (e.g., sycophancy, evil, assistant-ness) moves more per unit fine-tuning than baseline, i.e. higher susceptibility to a standard persona-shifting dataset. This measures "suggestibility", the closest analogue of set-and-setting sensitivity.
5. **Persistence.** Persistence half-life = steps/time until effect drops 50%, with and without further training, with relearning-attack controls.

**Experiment seeds (ordered by feasibility)**

1. *Trip → integration vs integration-only.* On an open-weight model (e.g., 1-8B), arms: (A) SFT only; (B) Gaussian weight noise (σ sweep) then SFT; (C) transient SAE-feature/steering perturbation during the first N steps of SFT, then removed; (D) NoisyTune-style baseline; (E) shrink-and-perturb baseline; (F) dropout-matched control. Outcomes: window metrics 1-4, final task accuracy, safety/refusal profile, persona-vector drift, behaviour on trained-in "over-canalised" quirks. Key controls: matched weight-norm change, matched steps, multiple seeds. Prior work suggests noise can *degrade safety* (arXiv 2505.13500), so measure both directions.
2. *Anneal the perturbation.* Compare constant noise vs a schedule decaying to zero (simulated-annealing/TEMP) vs a single pulse.
3. *Preventative-steering mirror.* Persona-vector preventative steering is already a "setting-dependent training" paradigm. Test whether a transient high-entropy window (perturbation) *increases* the effect of steering/inoculation during fine-tuning.
4. *Treating over-canalisation.* Take a model fine-tuned into a rigid state (EM, sycophancy persona, strong mode collapse) and test whether perturbation + short benign SFT yields deeper reversal than benign SFT alone, using the conditional-misalignment and relearning tests as the stringent criterion.
5. *Plasticity-loss induction then rescue.* Induce plasticity loss by long continual fine-tuning on shifting tasks (Dohare-style at LLM scale), then compare rescues: continual-backprop-style reset, shrink-and-perturb, noise pulse, steering pulse.
6. *Pretraining-time analogue of critical periods.* On small models, apply a Kleinman-style transient deficit or transient noise at varying onset times, mapping the sensitive window.
7. *Measurement hygiene.* Report SAE-feature and persona-vector trajectories through the window. The persona-features literature gives both readout and steering handles.

**Where the analogy breaks**

- Psychedelic after-effects are receptor-initiated and cell-type-specific (5-HT2A on L5 PT neurons) and *activity-dependent* (Jiang 2026). Weight noise is not receptor-targeted. Only SAE/feature-level interventions have comparable specificity.
- Humans have dissociable acute and lasting mechanisms (Shao 2025). In an LLM, a transient activation intervention leaves **no weight change** unless training occurs, so "lasting change" requires gradient updates. The mapping is then perturbation → altered gradient landscape → learning, not perturbation → intrinsic persistence. Weight-space noise does persist but is not "transient".
- Brains have ECM, glia, neuromodulators, sleep, and a developmental clock. A deployed LLM has none of these, and "critical period" is defined by training stage, not age.
- Spine growth is a biological investment with a metabolic cost; nothing analogous constrains noise.
- Human outcomes are confounded by expectancy/functional unblinding and therapy. LLM effects are cleanly measurable, which is an advantage but also means no cross-species validation of the "beneficial" label.
- Whether the observed changes inform LLM "consciousness" or self-models is **not supported by anything in this domain**. This report supports only that perturbation-then-learning dynamics can be measured. Treat any link to consciousness as speculative and out of scope here.
- Hype caution: suggestive 2026 results (Neural Thickets, grokking-noise speedups) are single-preprint and partly disputed.

## Repos, datasets and tools (verified with `git ls-remote HEAD` unless marked)

- https://github.com/shibhansh/loss-of-plasticity: code for Dohare et al. (continual backprop, plasticity experiments). MIT licence.
- https://github.com/safety-research/persona_vectors: persona vector extraction, monitoring, preventative steering (Chen et al. 2025). Apache 2.0.
- https://github.com/emergent-misalignment/emergent-misalignment: EM datasets/code from Betley et al. MIT licence.
- https://github.com/davda54/sam: SAM optimiser (PyTorch).
- https://github.com/timgaripov/swa: reference SWA implementation.
- https://github.com/ironjr/grokfast: Grokfast gradient filtering for accelerated grokking.
- https://github.com/test-time-training/ttt-lm-pytorch: TTT layers (earlier TTT-LM line, not TTT-E2E itself).
- https://github.com/CHATS-lab/verbalized-sampling: Verbalized Sampling code.
- https://github.com/TransformerLensOrg/TransformerLens: activation hooks/patching for open-weight models.
- https://github.com/EleutherAI/sae: SAE training library (EleutherAI).
- https://github.com/google/dopamine: ReDo (dormant-neuron) code is in `dopamine/labs/redo/`.
- https://github.com/test-time-training/e2e: TTT-E2E code (added by fact-check).
- https://github.com/JordanAsh/warm_start: shrink-and-perturb (Ash & Adams).
- https://github.com/neelsjain/NEFTune: noisy-embedding fine-tuning.
- https://github.com/sunrainyg/RandOpt: RandOpt / Neural Thickets.
- https://github.com/safety-research/inoculation-prompting: inoculation prompting code; its README points to https://arxiv.org/abs/2510.05024, a different ID from the 2510.04340 cited in 2.5.
- NoisyTune: Microsoft/author repo not verified (a guessed URL failed); implementation is a few lines, re-implement from the ACL paper.
- Datasets: EM insecure-code and benign-control sets (in the emergent-misalignment repo); persona-vector trait datasets (in persona_vectors repo). Others (e.g., unlearning WMDP/TOFU) were not retrieved this session.
- Data from human work: SV2A PET and trial datasets are not public that I could verify.

## Open questions / gaps nobody has filled (as of Dec 2026, to the extent my searches show)

1. No published test of **transient perturbation → brief fine-tuning vs fine-tuning alone** with window/persistence metrics and safety controls at LLM scale. NoisyTune is the nearest, and it is a 2022 small-model result; NEFTune (noise *during* fine-tuning) is also close. **This novelty claim was not independently tested: no counter-example search could be run. Do a literature search before claiming it.** The same applies to items 2-6.
2. No operational "LLM plasticity window" definition has been standardised or tied to a perturbation event.
3. No work I found that tests the TEMP/canalisation prediction in a model: that a high-entropy phase changes *which* attractor a model falls into during subsequent learning, rather than just damaging it.
4. EM reversal depth (masking vs erasure) as a function of preceding perturbation is untested.
5. Whether feature-level perturbations (SAE-targeted) produce more beneficial post-training changes than isotropic noise is untested.
6. Human: no adequately powered, placebo-controlled structural-plasticity (SV2A) result; no direct test that context during the post-dose window changes lasting outcomes (the setting signal in Johansen 2026 is a subgroup finding).
7. Psychedelic-sleep/reconsolidation and overfitted-brain tests were outside my retrieved evidence. I cannot say they do not exist.
8. Searches for papers that explicitly frame LLM perturbation as "psychedelic" returned none. Either it is genuinely empty, or such papers use other terms. A direct arXiv keyword search is recommended as a follow-up.

## Sources

1. Shao et al. 2021, Neuron. https://pubmed.ncbi.nlm.nih.gov/34228959/
2. Shao, Liao et al. 2025, Nature 642:411. https://ideas.repec.org/a/nat/nature/v642y2025i8067d10.1038_s41586-025-08813-6.html ; https://pmc.ncbi.nlm.nih.gov/articles/PMC11566025
3. Jiang et al. 2025/26, Cell. https://alexkwanlab.org/wp-content/uploads/2026/01/jiangCell2026.pdf ; https://www.news.cornell.edu/stories/2025/12/dose-psilocybin-dash-rabies-point-treatment-depression
4. Nardou et al. 2023, Nature. https://pmc.ncbi.nlm.nih.gov/articles/PMC10284704/ ; https://www.hopkinsmedicine.org/news/newsroom/news-releases/study-shows-psychedelic-drugs-reopen-critical-periods-for-social-learning
5. Carhart-Harris et al. 2023, Neuropharmacology. https://spiral.imperial.ac.uk/entities/publication/7d694f23-e595-48dd-9a5f-93ccba93ad59
6. REBAS 2023, Sci Rep. https://www.nature.com/articles/s41598-023-28111-3
7. Johnson (QRI) Neural Annealing. https://qri.org/blog/neural-annealing
8. Johansen et al. 2026. https://www.nature.com/articles/s41398-026-04285-y ; SYNVEST https://cdn.clinicaltrials.gov/large-docs/20/NCT06512220/Prot_SAP_001.pdf
9. Timmermann et al. 2021. https://link.springer.com/10.1038/s41598-021-01209-2
10. McGovern/Laukkonen 2024 (FIBUS). https://doaj.org/article/a8f9c2db5c3a4379aba57f821e77f18f
11. Trends Neurosci TrkB critique. https://www.cell.com/trends/neurosciences/fulltext/S0166-2236(24)00154-1
12. COMPASS Phase 3. https://ir.compasspathways.com/News--Events-/news/news-details/2026/Compass-Pathways-Successfully-Achieves-Primary-Endpoint-in-Second-Phase-3-Trial-Evaluating-COMP360-Psilocybin-for-Treatment-Resistant-Depression/default.aspx ; https://www.psychiatrictimes.com/view/fda-accepts-comp360-psilocybin-nda-for-treatment-resistant-depression
13. Hoel 2021, Overfitted Brain. https://arxiv.org/abs/2007.09560
14. Dohare et al. 2024, Nature. https://arxiv.org/abs/2306.13812 ; https://www.amii.ca/research/loss-of-plasticity-in-deep-continual-learning
15. Shin et al. 2024, DASH. https://arxiv.org/html/2410.23495v1
16. Achille et al. 2019. https://arxiv.org/abs/1711.08856 ; Kleinman et al. 2024. https://arxiv.org/abs/2308.12221
17. Hernandez-Garcia et al. 2026. https://arxiv.org/pdf/2606.24752 [UNVERIFIED-ID]; Weight Decay Improves LM Plasticity. https://arxiv.org/pdf/2602.11137 ; Overtrained LMs. https://arxiv.org/pdf/2503.19206 ; LR decay sharpness. https://arxiv.org/html/2604.13627v1 [UNVERIFIED-ID]
18. Li et al. 2024 forgetting/SAM. https://arxiv.org/html/2406.04836v1 ; Sanyal et al. 2023. https://arxiv.org/pdf/2306.03241
19. NoisyTune. https://aclanthology.org/2022.acl-short.76 ; PATS https://arxiv.org/pdf/2210.12403 ; NoiseFiT https://arxiv.org/abs/2504.03302 ; LaPael https://arxiv.org/pdf/2411.00686 ; Noise degrades safety https://arxiv.org/html/2505.13500
20. Neural Thickets critiques. https://kyutai.org/logit-psv/ ; https://arxiv.org/html/2611.01262 [UNVERIFIED-ID]
21. Grokking: https://arxiv.org/pdf/2311.06597 ; https://arxiv.org/pdf/2602.16967 [UNVERIFIED-ID]; Grokfast https://arxiv.org/html/2405.20233v2
22. Betley et al. 2025. https://arxiv.org/abs/2502.17424
23. OpenAI persona features. https://arxiv.org/html/2506.19823 ; https://openai.com/index/emergent-misalignment/ ; https://alignment.openai.com/helpful-assistant-features/
24. Persona vectors. https://arxiv.org/abs/2507.21509 ; preventative steering audit https://arxiv.org/pdf/2611.17620 [UNVERIFIED-ID]
25. Inoculation prompting. https://arxiv.org/html/2510.04340v1 ; Conditional misalignment https://neurips.cc/virtual/2026/poster/151278
26. Unlearning relearning. https://arxiv.org/html/2406.13356v4 ; https://arxiv.org/abs/2505.22310 ; https://blog.ml.cmu.edu/2025/05/22/unlearning-or-obfuscating-jogging-the-memory-of-unlearned-llms-via-benign-relearning
27. Verbalized Sampling. https://arxiv.org/abs/2510.01171
28. TTT-E2E. https://arxiv.org/html/2512.23675v1 ; https://developer.nvidia.com/blog/reimagining-llm-memory-using-context-as-training-data-unlocks-models-that-learn-at-test-time

## Verification log (independent fact-check)

Checked 2026-12-25. **Coverage is limited.** The shared web-search budget allowed one search. Direct fetches of pmc.ncbi.nlm.nih.gov, pubmed.ncbi.nlm.nih.gov, arxiv.org, www.nature.com, alexkwanlab.org, ir.compasspathways.com, www.psychiatrictimes.com, neurips.cc and kyutai.org failed to resolve in this session. GitHub was reachable. "Could not verify" means not checked against a source; it does not mean the claim is false. No search for missed 2025-2026 work or for counter-examples to the gap claims could be run; the additions above come from GitHub READMEs and are not a literature sweep.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Nardou 2023 reopening durations; duration tracks acute human effects; ECM inferred | confirmed (search-result summary, not the full paper) | https://pmc.ncbi.nlm.nih.gov/articles/PMC10284704/ ; https://www.hopkinsmedicine.org/news/newsroom/news-releases/study-shows-psychedelic-drugs-reopen-critical-periods-for-social-learning |
| 2 | Psychedelic effects are uniformly 5-HT2A-initiated | corrected: MDMA, ketamine, ibogaine reopening did not use the serotonin receptor (same search summary) | as row 1 |
| 3 | Dohare et al., Nature 632:768-774: plasticity loss; continual backprop; random non-gradient component needed | confirmed (authors' repo README). L2/shrink-and-perturb detail not checked | https://github.com/shibhansh/loss-of-plasticity |
| 4 | Persona vectors include preventative training-time steering and trait datasets | confirmed (repo README). Immunisation effect size not checked | https://github.com/safety-research/persona_vectors |
| 5 | EM: insecure-code data with secure and educational controls | confirmed that the datasets exist; the behavioural results were not checked | https://github.com/emergent-misalignment/emergent-misalignment |
| 6 | All 11 listed GitHub repos exist | confirmed (`git ls-remote HEAD`); none removed | GitHub |
| 7 | ReDo code location in dopamine | confirmed: `dopamine/labs/redo/` | https://github.com/google/dopamine |
| 8 | Verbalized sampling 1.6-2.1× diversity; ICML 2026 | corrected to the README's 2-3×; the 1.6-2.1× figure and the venue could not be verified | https://github.com/CHATS-lab/verbalized-sampling |
| 9 | Neural Thickets / RandOpt exists (Gan & Isola 2026) | confirmed (repo README). The logit-bias dispute (kyutai, 2611.01262) could not be verified | https://github.com/sunrainyg/RandOpt |
| 10 | Shao 2021: ~10% spine increase, ~1 month | could not verify | https://pubmed.ncbi.nlm.nih.gov/34228959/ |
| 11 | Shao 2025: PT dependence, IT null, 5-HT2A knockout spares acute effects | could not verify | https://pmc.ncbi.nlm.nih.gov/articles/PMC11566025 |
| 12 | Jiang et al., Cell: activity-dependent rewiring of PT inputs | could not verify | https://alexkwanlab.org/wp-content/uploads/2026/01/jiangCell2026.pdf |
| 13 | Johansen 2026 SV2A PET null, n=15, 0.3 mg/kg, open-label | could not verify | https://www.nature.com/articles/s41398-026-04285-y |
| 14 | COMP005/006 MADRS 3.6 / 3.8; PDUFA 2027-07-04; priority review | could not verify (regulatory status: check before use) | https://ir.compasspathways.com/ ; https://www.psychiatrictimes.com/view/fda-accepts-comp360-psilocybin-nda-for-treatment-resistant-depression |
| 15 | Plasticity-loss scaling in LLMs (2606.24752); weight decay (2602.11137); LR decay (2604.13627) | could not verify | arxiv.org |
| 16 | OpenAI: ~200 benign samples reverse EM | could not verify | https://arxiv.org/html/2506.19823 |
| 17 | Conditional misalignment (NeurIPS 2026) | could not verify | https://neurips.cc/virtual/2026/poster/151278 |
| 18 | Grokking perturbation numbers (2602.16967); preventative-steering audit (2611.17620) | could not verify | arxiv.org |
| 19 | [UNVERIFIED] items: UC Santa Cruz stress study; Moliner TrkB; plasticity injection; over-refusal / persona rigidity | could not verify (ReDo code exists, row 7; the ReDo paper was not checked) | none |
| 20 | Gap: no test of transient perturbation → brief fine-tuning vs fine-tuning alone (and gaps 2-6) | could not verify; no counter-example search was possible | none |
