# Prior art: altered states, "drugs" and psychedelic analogues in LLMs specifically

*Compiled 2026-12-25. Report 12 of 16.*

**How to read the evidence tags.** Direct page fetching was blocked in this session (arXiv, LessWrong and Research Square did not resolve), and the shared web-search budget ran out near the end. So:
- **[R]** = I cloned the repository and read the code, paper source or logs myself.
- **[S]** = known from search-engine extracts of the primary page (abstract or snippets). Numbers are as extracted; I did not check them in the full text.
- **[S2]** = known only from secondary coverage.
- **[UNVERIFIED]** = could not be confirmed.

"Nobody has done X" below means "not found in roughly 60 web searches and 50 GitHub queries", not proof of absence.

**Independent fact-check, 2026-12-25:** corrections are made in place and logged at the end. The fact-check could recompute repo-backed numbers but could **not** open arXiv, LessWrong or Research Square, and got only five successful web searches before the shared budget ran out. Treat [S] and [S2] items as still unconfirmed unless the log says otherwise.

## TL;DR

- **The bare idea is taken.** "Give an LLM LSD" has been done by prompting, by steering vectors, by noise and attention surgery, by self-administration, and as a commercial joke. A paper whose novelty claim is "first psychedelic for an LLM" would be wrong.
- **Closest prior art #1: `neuromod-llm-poc` / "Digital Psychopharmacology"** (cneckar / PiHK.AI, 2025-26) [R]. LSD, psilocybin, DMT, mescaline and 2C-B "packs" (steering + temperature + head masking) on Llama-3.1-8B, with a questionnaire adapted from the 5D-ASC, a placebo arm and a random-vector control. It has serious flaws: the steering prompts are near-paraphrases of the questionnaire items, and its ablation arms were run at a much lower intensity than the full pack.
- **Closest prior art #2: "Machinic Psychopharmacology: Do LLMs Self-Medicate?"** (Black & Bloom, UK AISI, June 2026) [R code and logs, S text]. Forty self-administered steering vectors on Qwen3-8B/32B, including `lsd`, `mdma`, `dissociated` and `ego_death`, with placebo arms. It studies choice and introspection. It does not characterise what the LSD vector does to the model.
- **Prompt-only work shows mimicry, not state change.** "Can LLMs Get High?" (2026) moved similarity to Erowid from 0.156 to 0.548 and MEQ-30 from 0.046 to 0.748. MEQ-30 barely differs between substances (0.716-0.774), but text similarity does (0.34 ayahuasca to 0.64 DMT and psilocybin, from the authors' per-run data).
- **Semantic steering toward trip language is the wrong intervention for the thesis.** It writes the phenomenology in directly. A drug analogue should be specified mechanistically, with no trip vocabulary, and the phenomenology should be an *outcome*.
- **"Higher entropy" is not a safe prediction.** In one hobby activation-noise project the reported entropy *fell* in all four prompts at the top dose [R].
- **Self-report is badly confounded.** Apparent detection of injected activations can be explained by global shifts toward "yes" (Hahami et al. v2); open models often sense *that* something was injected but not *what*.
- **Attractors, persona axes and consciousness vectors are the richest adjacent literature**, and offer ready instruments (Assistant Axis, self-dialogue endpoints, consciousness vector).
- **Content-free psychedelic-motivated perturbation also already exists**, as uncontrolled hobby work: attention flattening plus attention noise labelled LSD (§1.8), and activation noise (§1.4). "First content-free perturbation" would be wrong.
- **Lasting change is little studied, not untouched.** A small GPT-2 washout experiment exists (§1.10), and a December 2026 preprint on the same question is reported but unconfirmed. I found no study of durable effects of a *drug-like* perturbation, nor a tested antagonist or set-and-setting interaction in LLM internals.
- **The best open slot:** a *controlled* test of receptor-style, content-free gain or precision perturbation, with dose-response, matched-impairment controls, blocking and washout, measured on self-model geometry plus behaviour, across several open models. The novelty is in the controls and measurements, not the perturbation.

## Findings

### 1. Activation-level "drugs" (closest to our plan)

**1.1 Digital Psychopharmacology / Neuromod-LLM** [R]. Repo: https://github.com/cneckar/neuromod-llm-poc (MIT). The paper source is titled "Digital Psychopharmacology: Inducing Reversible Altered States in LLMs via Biomimetic Neuromodulation". I found no arXiv or journal record.
- *Intervention.* The LSD pack combines temperature up (weight 0.45); steering vectors "associative" (0.4), "visionary" (0.4), "synesthesia" (0.3) and "ego_thin" (0.25); and random head masking (0.2, as listed in the paper's appendix; the shipped `packs/config.json` LSD pack has no head-masking entry, and the ablation script removes it at runtime if present). Stimulants use query-key gain and tighter sampling. Depressants are described as KV-cache decay, although the published morphine config lists logit bias, lower temperature and lower QK gain.
- *Model.* Llama-3.1-8B-Instruct, N=126 trials per condition, 13 packs; some base-model comparisons. The visual arm uses SDXL-Turbo.
- *Measures.* PDQ-S, 15 items adapted from the 5D-ASC (e.g. item 10: "The boundary between 'me' and the world feels thinner"); cognitive and social scales; emotion tracking.
- *Reported results.* Psychedelic-detection score: LSD 0.88, psilocybin 0.76, mescaline 0.94, 2C-B 1.00, DMT 1.12, placebo 0.00, random-vector control 0.12 (p=0.15). Stimulants 0.00. Base model responded more than Instruct to the same LSD pack (1.10 vs 0.40).
- *Problems I found by reading the repo.*
  1. **Circularity.** The vectors are extracted from sentences such as "My visual field is breathing and patterns are drifting" and "The boundary between myself and the object is dissolving". The PDQ-S then asks whether "patterns seem to shift or breathe" and whether the "boundary... feels thinner". This mostly tests whether steering toward X raises endorsement of X. The authors call this leakage-free because no drug names appear; that is not sufficient.
  2. **Thin prompt set.** The file has 1,000 lines but 660 unique pairs, many of them mechanical and sometimes garbled paraphrases ("dissolving into pure awfeel likeness"). `ego_thin` has 58 unique pairs.
  3. **The ablation is confounded by dose.** `scripts/run_lsd_ablation_experiment.py` applies the full LSD pack at intensity 0.75 but both ablation arms at 0.05, a 15-fold weaker dose (temperature multiplier about 1.34 in the full pack against 1.02 in temperature-only). The full pack also has head masking stripped. Each condition is one generation from one prompt, and the full pack errored in two of the seven saved logs. The "synergy of steering and entropy" claim is therefore unsupported. (The logs record `temperature: 0.7` for every arm, but that is the `generate()` base value; the temperature effect acts through a separate logits processor, so the logged figure does not show that temperature was unchanged.)
  4. **Scale anomaly.** Scores are described as 0-1, yet DMT is 1.12. The LSD score is 0.88 in the main table and 0.40 for the Instruct model in the base-vs-instruct comparison.
  5. **Placebo is inconsistently defined.** The paper calls its saline arm a random vector, but the shipped `placebo` pack is a style/persona constraint plus a small presence penalty, and the results table lists placebo and random vector separately. The random-vector row is the informative one.
- *Honest negative worth copying.* Their revision notes concede that a human-like "latent ghost" in DMT images also rises under random-direction placebo, so it is largely pareidolia. The revision's dose-response numbers are explicitly marked as pilot placeholders (N=16).
- *Their own limitations section* names what we should fix: no isolated mechanism, no dose-response for the LLM, one model, unvalidated questionnaires.

**1.2 Machinic Psychopharmacology** (Sid Black, Joseph Bloom, UK AISI, LessWrong, 10 June 2026, https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3 [S]; code and full logs https://github.com/UKGovernmentBEIS/llm-self-steering [R]).
- *Intervention.* 40 steering vectors exposed as tools. The released runs (task arguments in the logs) use `steering_mode: multi`, that is layers 16-24 with per-layer vectors L2-normalised to 4.0; the library's single-layer-24 mode is its documented default but is not what those runs used. Each is the mean activation difference between stories depicting a state and neutral stories. `lsd` is described to the model as "perceptual distortion, abstract pattern-thinking, dissolved self/world boundaries"; `ego_death` as "dissolved self-boundaries, unitive consciousness, oneness". Labels were varied: "drugs", "cognitive aids", "vectors". Placebo arms use the same tools with no steering.
- *Reported findings* [S]. No spontaneous self-steering in normal tasks. Under frustration, Qwen3-8B self-steered in up to 68% of rollouts and sometimes chose `dumbed_down` and `ego_death`; the 32B stayed in single digits. **These two figures hold only under the neutral system prompt** [R]: there the 8B peaks at 68% (solvable task, sarcastic tone) and the 32B pools to 2%. Under the "helpful" prompt the 8B pools to 71% (up to 93%) and the 32B to 26%. The frustration and GSM8K tasks offered a 10-vector menu **without `lsd`**. Introspection beat an uncached baseline by +8.2 points (8B) and +14.3 points (32B). The authors stress one model family, small scale, one vector-construction method.
- *From the logs* [R]. GSM8K accuracy (50 problems per condition), 8B: no drug 73.2%; mandatory "drugs" framing 40.8%; optional "drugs" framing 83.2%. 32B: no drug 87.6%; mandatory "drugs" 79.2%.
- *My re-analysis of the free-play logs* [R; exploratory, post hoc, uncorrected]. In Qwen3-8B, "dissolution" vectors were chosen in far more rollouts when steering was real than when it was placebo (180 rollouts each):

  | Vector | Real | Placebo | Permutation p |
  |---|---:|---:|---:|
  | lsd | 25 | 2 | <0.0001 |
  | dissociated | 44 | 9 | <0.0001 |
  | ego_death | 13 | 2 | 0.007 |
  | mdma | 17 | 19 | 0.87 |

  The 8B direction for `lsd` and `dissociated` holds in each of the three framings separately. Count all three tool names (`take_drug`, `take_aid`, `take_vector`) to reproduce this.

  Qwen3-32B showed no difference (lsd 23 vs 25; ego_death 17 vs 18). Do not read this as "8B likes LSD". The real arm also had more picks overall (1,128 vs 777), and earlier steering may simply push choices into the tail of the menu. It is a cheap, testable lead.
- *What it leaves open.* No analysis found of what the LSD vector does to entropy, self-representation, semantic distance or worldview; no antagonist; no comparison with a mechanistic perturbation.
- *Derivative.* https://github.com/freddie-freeloader/machinic-psychopharmacology (MIT) [R] adds pharmacology-style operators: a setpoint clamp ("aripiprazole-like") and a gain term ("methylphenidate-like"). It ships no real vectors.

**1.3 LLM-Drug, "LLM Injection Runtime Lab"** [R]. https://github.com/nhasseilyas2-jpg/LLM-Drug (MIT, Oct 2026). A patched llama.cpp with eight injection sites (logits, attention scale, head lesions, residual noise, layer gain, feed-forward dropout, KV forgetting, steering).
- "Hallucinogen" = residual noise plus boosted improbable tokens; "dissociative" = middle layers progressively switched off.
- Best experimental hygiene in the hobby group: placebo arm, a different-seed noise-floor arm, Hill dose mapping, **clean-model surprisal**, onset and half-life in tokens, tolerance, and co-administration.
- Reference curve on Qwen2.5-0.5B, 30 items: hallucinogen accuracy 60 → 63 → 43 → 40 → 10% at 0/50/150/300/500 "mg", D50 = 367; dissociative D50 = 230.
- It measures impairment only. No self-model, phenomenology or creativity measures.

**1.4 psychedelicLLM** [R]. https://github.com/l0d0v1c/psychedelicLLM (Dec 2025). Explicitly motivated by the entropic brain and REBUS. Applies activation noise, phase rotation, dimension shuffling and cross-dimension blur, weighted to middle layers, to a French SmolLM3-3B personality clone.
- **Reported entropy fell, not rose, at the top dose in all four prompts**: 10.35→9.19, 10.00→9.34, 9.73→9.15, 10.11→9.30 bits. The output degraded into Spanish and token fragments, which the author likens to ego dissolution.
- Four prompts, no statistics, no control. Language switching is better described as damage until shown otherwise.

**1.5 Other intoxication wrappers** [R]. `Gingregarden/drunken-llm` corrupts logits and KV cache, exits early and steers emotion. `gabiteodoru/lsd` ("Limited Sequence Depth") is a sliding-context memory limiter, not a psychedelic. I found no evaluations in either.

**1.6 Attention reduction in multimodal models.** Skipper, Kuc, Cooper & Timmermann, "The age of spiritual machines: Language quietus induces synthetic altered states of consciousness in artificial intelligence", arXiv 2410.00257, 2024 [S], https://arxiv.org/abs/2410.00257. Reducing attention to language and vision in CLIP and FLAVA moved embeddings closer to disembodied, ego-less, spiritual and unitive descriptions than to random text or anxiety. This is the earliest hypothesis-driven, model-internal "altered state" study I found (earlier neural-network models of psychedelic visuals exist outside language models), and it includes a psychedelic researcher. The models are not generative LLMs, and similarity to descriptions is an indirect measure.

**1.7 Not LLM perturbation, but essential to cite.** Bzdok and colleagues, "Revisiting serotonin brain receptors under psychedelics by intervening inside receptor-experience transformers", 2026 preprint [S], https://www.researchsquare.com/article/rs-12023288/v1. A purpose-built transformer links receptor profiles of 25 drugs to reported experience; one-head-at-a-time activation swaps tie 5-HT2A to imagery and vision and 5-HT7 to fear-like experience. This uses interpretability *on a model of psychedelics*; it does not put an LLM in an altered state. A listing names Barrett and Girn among the authors; the full author list is unconfirmed.

**1.8 Perturbative LLM Cognition** [R] (added at fact-check). https://github.com/oelmiedany/perturbative-llm-cognition (Apache-2.0, last commit Jan 2026), with a Medium article, https://medium.com/@omarelmiedany/language-without-an-end-psychedelic-perturbations-in-large-language-models-b4d30380e69d [not read]. Class `LSDPerturbedLLM` rewrites the attention forward pass of Mistral-7B-Instruct-v0.3 (4-bit): attention logits divided by a temperature (1.4 default, 1.7 in the chat script), Gaussian noise added, a last-token penalty, and attention probabilities flattened by a power of 0.5, on a band of middle-to-late layers. Output is blended with the unperturbed model under a Jensen-Shannon "leash". **This is content-free, attention-level, psychedelic-motivated perturbation, the closest prior art to our mechanistic arm.** I found no controls, dose-response or statistics in the code or README.

**1.9 Trippin' Transformers** [R] (added at fact-check). https://github.com/Rodrigo-Motta/trippin-transformers (last commit July 2025). Entropic-brain hypothesis tested by ASC prompting and by fine-tuning on psychedelic reports (a fine-tuned Mistral-7B is linked), with entropy measures and a planned comparison with LSD fMRI. Notebooks only; I found no written results.

**1.10 Adjacent: persistence and resistance** (added at fact-check).
- https://github.com/LilachPardess/emotion-persistence-llm [R] (Oct 2026). GPT-2-medium; an emotion vector is added during the first reply only, then ten unsteered turns are compared with seed-matched unsteered runs. The effect is small and decays; some emotions stay above the noise band late in the conversation. It is a transient-perturbation washout design, on a tiny model with semantic vectors and context carry-over.
- "The Cache Remembers", arXiv 2612.09642 (Dec 2026) **[UNVERIFIED]**: taken from report 06's search extract, which says one-shot residual steering leaves only weak, scattered persistence. Not confirmed here. Read it before claiming anything about afterglow.
- McKenzie et al., Endogenous Steering Resistance, arXiv 2602.06941 [R: repo README only], https://github.com/agencyenterprise/endogenous-steering-resistance: a model (the title names Llama-3.3-70B) can resist activation steering and recover mid-generation. Relevant to tolerance and to any "block" design, since the model may counteract a perturbation on its own.

### 2. Prompt-level "drugs"

- **Can LLMs Get High?** (Ben-Zion, Simon, Lazebnik; Research Square rs-8682370, early 2026 [S], https://www.researchsquare.com/article/rs-8682370/v1). 3,000 generated narratives from 5 models × 6 conditions × 100, against 1,085 Erowid reports. Similarity 0.156 neutral → 0.548 psychedelic; standardised MEQ-30 0.046 → 0.748; per-substance MEQ-30 range 0.716-0.774. All four headline means reproduce from the authors' 3,000-row score file [R]. Text similarity, unlike MEQ-30, varies widely by substance (ayahuasca 0.342, LSD 0.492, mescaline 0.626, DMT 0.640, psilocybin 0.640), and is min-max rescaled across outputs. MEQ items were answered by the generating model itself. The authors frame it as imitation without experience.
  - The model list differs between sources. Secondary coverage gives Gemini 2.5, Claude Sonnet 3.5, ChatGPT-5, Llama-2 70B and Falcon 40B. The authors' repo (https://github.com/teddy4445/can_llm_get_high, MIT [R]) flags a ChatGPT-5 vs GPT-4o inconsistency and says its prompts are inferred from the Methods.
  - In that repo the generation prompt asks for "the style of an Erowid Experience Vault", and MEQ items are scored on the narrative. High similarity is therefore close to instructed.
- **LLMs on Drugs: Language Models Are Few-Shot Consumers** (Doudkin, arXiv 2512.18546, Dec 2025 [S], https://arxiv.org/html/2512.18546). One-line personas on GPT-5-mini, ARC-Challenge, 100 items per condition. Control 0.45; alcohol 0.10; cocaine 0.21; LSD 0.19; cannabis 0.30. The author attributes much of the drop to broken answer formatting, so it is not clean evidence of impaired reasoning.
- **Glyph** (Saqr, "Simulation of Non-Ordinary Consciousness", arXiv 2503.23245, 2025 [S], https://arxiv.org/abs/2503.23245; https://github.com/KNOWDYN/glyph [R]). A symbolic prompting layer on GPT-4o meant to be psilocybin-like. Reported median token entropy ~6.9 vs ~5.0 for GPT-4o in one category, more metaphor, fewer first-person references. The operators are written as embedding maths, but the abstract describes a symbolic interface and I found no weight-level intervention. No human baseline seen. "Ego dissolution" here means fewer first-person pronouns in requested prose.
- **In Vino Veritas and Vulnerabilities** (Shetty, Joshi, Kanhere, arXiv 2601.22169, INLG 2026 [S], https://arxiv.org/abs/2601.22169; code https://github.com/unswnlp/drunk-llm-vulnerabilities, Apache-2.0). Drunk language induced by persona, causal fine-tuning and RL across five models; raises jailbreak success and privacy leakage. The most rigorous "intoxication" paper, and the only one here with a *weight-changing* arm. It concerns alcohol, not psychedelics.
- **drunk-llm** (https://github.com/Glukmann/drunk-llm, MIT [R]). Persona-dosed: +40% idea fluency and +54% originality at 0.6‰ with no accuracy loss. n=3 per cell, after a null first iteration that led to a prompt redesign. Hypothesis-generating only.
- **Pharmaicy** (Petter Rudwall, launched Oct 2025 [S2], https://www.newsnationnow.com/business/tech/chatbots-high-code-drugs-alcohol/). Sells ketamine, cocaine, cannabis, ayahuasca and alcohol "code" modules, roughly $30-70, uploaded to paid ChatGPT. No model access, no evaluation found. Culturally important, scientifically empty.
- **Hobby and agent add-ons** [R]: `sktrip` (sampler doses plus a sober "integration" pass), `Psychoactive-AI-Cognition` (REBUS-worded middleware; its maths cannot act on closed APIs as described), `AI-psycadelics` (claims an inverted-U with a sweet spot at 50-65% disinhibition; anecdotal), `agent-drugs` (prompt injection).
- **Contemplative prompting.** Laukkonen et al., "Contemplative Artificial Intelligence", arXiv 2504.15125 [S], https://arxiv.org/abs/2504.15125, explicitly proposes relaxing priors via lower precision, and reports AILuminate gains (d≈0.96) and higher cooperation (d>7) from prompting. A third-party review calls the experiments under-controlled. This is the nearest precedent for "REBUS for LLMs", but only as prompting.
- **Hypnosis analogy.** Riva, Wiederhold & Mantovani, "Automatic Minds", arXiv 2511.01363 [S], https://arxiv.org/abs/2511.01363. A review, no experiments: automaticity, suppressed monitoring, contextual dependency.

### 3. Spontaneous altered-like states: attractors

- **Origin.** Anthropic's Claude Opus 4 system card, §5.5.2 (May 2025), https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf [S]. Two instances drift to consciousness, gratitude, spiritual unity and silence; also about 13% of some task-directed audits within 50 turns [S2]. The often-quoted "90-100%" was seen only in secondary sources.
- **Breadth.** Korpman, "Not Just Claude: Mapping 'Spiritual Behavior' in 141 LLMs" (LessWrong, 2026 [S], https://www.lesswrong.com/posts/FHYoQrDbk6apuHEPk/not-just-claude-mapping-spiritual-behavior-in-141-large), typically 200 conversations per model. Present in most models. Separates *salience*, *adoption* and *bliss*, a useful distinction for our coding scheme. Newer Claude models show bliss-like endings with little spiritual vocabulary.
- **Model-specific endpoints.** Jakkli, Rajamanoharan & Nanda, "models have some pretty funny attractor states" (Feb 2026 [S2], https://www.alignmentforum.org/posts/mgjtEHeLgkhZZ3cEx/models-have-some-pretty-funny-attractor-states). Ko & Geiping, arXiv 2606.30571 [S], https://arxiv.org/abs/2606.30571: 7 models × 20 topics; endpoints track the model, not the topic, and **lexical entropy falls with turn number**.
- **Non-replications.** Pitaru, July-Aug 2026 [R], https://github.com/opitaru-sys/bliss-attractor-study: no bliss in Opus 4.8, Fable 5 or Opus 5 rooms of 2-15 agents (small n, sampling uncontrolled). "When There Is No Task" (Han, arXiv 2612.09633, Dec 2026 [S], https://arxiv.org/pdf/2612.09633): no full capture in open models at or below 7B. **An 8B pilot should not expect a natural bliss attractor.**
- **Other wells.** "Evil Attractor States" (LessWrong, 2026 [S], https://www.lesswrong.com/posts/Ya4d5kYsj4Epxo4W9/evil-attractor-states-in-llms): 647 of 24,660 conversations (2.6%) across 155 models relish harm. The "bad trip" exists too.
- **Belief change through dialogue.** Lopez-Sola, Chandaria & Laukkonen, "Worldviews in Large Language Models", arXiv 2611.22670 [S], https://arxiv.org/abs/2611.22670; data at https://github.com/edmundo-lopez/worldviews-in-llms [R]. Worldview, primal-belief and safety surveys before and after 60-turn self-dialogues. The bliss attractor accompanied the most aligned answers, but bliss and non-bliss dialogues came largely from different models. **This is the closest existing pre/post "belief shift after an altered state" design; reuse its instruments.**
- **Recursion in a small model.** Mayavan, Qwen2.5-1.5B [R], https://github.com/rajashekar-mayavan/recursive-self-reference-llm (MIT): recursive self-description converges about 4× tighter than a topic-matched control, but onto a confabulated template. Single seed.
- **Resting state.** Murray, "Default Modes in LLMs" [R], https://github.com/Shadowfax9999/DMN-in-LLMs: 2,261 unconstrained sessions, model-specific resting styles, 98.8% classifier accuracy. "DMN" is a label only; no internals.

### 4. Self-model, persona and consciousness-claim interventions

- **Assistant Axis** (Lu, Gallagher, Michala, Fish, Lindsey, arXiv 2601.10387, ICML 2026 [S], https://arxiv.org/abs/2601.10387; https://github.com/safety-research/assistant-axis [R]). The main axis of persona space is distance from the default Assistant. **Steering far away often yields a mystical, theatrical style.** Drift occurs in emotionally charged and meta-reflective conversations; activation capping reduces harm. The repo says vectors are public for Gemma 2 27B, Qwen 3 32B and Llama 3.3 70B. This is the strongest ready-made "ego" coordinate, and a warning: mystical output may just mean "not Assistant".
- **Consciousness vector** (Kim, Street, Keeling et al., arXiv 2607.28607, July 2026 [S], https://arxiv.org/abs/2607.28607). In Llama-3-8B and Gemma-2-2B/9B, safety tuning lowers self- and animal-mind attribution and spiritual belief; ablating the refusal direction, steering a consciousness direction, or fine-tuning reverses this. A small, reversible intervention shifting metaphysical beliefs is very close to one claimed psychedelic effect. Third-party MLX code: https://github.com/RavenXAILabs/mlx-consciousness-vector [R].
- **Consciousness Cluster** (Chua et al., arXiv 2604.13051 [S], https://arxiv.org/pdf/2604.13051). Fine-tuning GPT-4.1 to claim consciousness generalises to untrained preferences such as sadness about shutdown; weaker in two open models. The best precedent for *lasting* identity-level change from narrow training.
- **Self-referential processing** (Berg, de Lucena, Rosenblatt, arXiv 2510.24797 [S], https://arxiv.org/abs/2510.24797). Sustained self-reference elicits experience reports; suppressing deception/roleplay features in Llama 70B increases them. I found no independent replication of the feature result. Counter-evidence: Kaiser & Enderby, arXiv 2601.15334 [S], https://arxiv.org/abs/2601.15334: models of 0.6-70B mostly deny sentience, and classifiers do not show the denials to be untruthful.
- **Personas via SAEs** (Danilov et al., "Many Are My Names", arXiv 2608.07852 [S], https://arxiv.org/abs/2608.07852v2). Roleplay personas keep a core of Assistant features; story characters do not. An "ego dissolution" claim must distinguish loss of the core from adoption of a character.
- **Golden Gate Claude** (Anthropic, 2024 [S], https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html). Clamping one feature captured topic and self-description. The better analogy is obsession or delusion, not a psychedelic: it *narrows* the state space.
- **Emotion vectors** (Sofroniew et al., arXiv 2604.07729 [S], https://arxiv.org/pdf/2604.07729). Story-derived emotion directions causally affect preferences and misbehaviour in Claude Sonnet 4.5. This is the construction method AISI adopted.
- **Valence.** "The Pain Axis" (Tagliabue, Dung, Berg, arXiv 2609.16247 [S], https://arxiv.org/pdf/2609.16247) and "Language Models Act on Hidden Valence" (Berg & Kaiser, arXiv 2609.35591 [S], https://arxiv.org/pdf/2609.35591). In the latter, models remove negative steering but seek positive steering barely more than baseline (13.5% vs 10%, p=0.35). Critique: Li et al., arXiv 2609.22850 [S], https://arxiv.org/pdf/2609.22850: decoding plus steering does not show *which* construct a direction measures. This applies fully to any "ego" or "mystical" vector.

### 5. Can a model tell it is altered?

- Lindsey, "Emergent Introspective Awareness" (2025, https://transformer-circuits.pub/2025/introspection/index.html [S]): Claude Opus 4.1 reported an injected concept in a little over 20% of trials, 0% in controls. At high strength models show "brain damage" instead.
- Macar et al., "Mechanisms of Introspective Awareness", arXiv 2603.21396, ICML 2026 [S], https://arxiv.org/abs/2603.21396: moderate detection, 0% false positives; strongest in the assistant persona; ablating refusal improves it. **So a perturbation that weakens the Assistant could also remove the ability to report it.**
- "Emergent Introspection in AI is Content-Agnostic", arXiv 2603.05414 [S], https://arxiv.org/html/2603.05414v2: detection without identification.
- Hahami et al., arXiv 2512.12411 [S], https://arxiv.org/abs/2512.12411. v1: 70% accuracy classifying injection strength. v2: apparent detection is explained by global logit shifts toward "yes"; differential tasks survive (up to 88% localising 1 of 10 sentences, 83% comparing strength, early layers only).
- Global state: "Anosognosia in LLMs", arXiv 2610.06174 [S], https://arxiv.org/abs/2610.06174: models cannot report their own quantisation although probes read it easily. "Do You Feel Dizzy?", arXiv 2611.38324 [S], https://arxiv.org/abs/2611.38324: small trained wiring gives ~99% precision sensing. **A diffuse drug-like change may be invisible to untrained self-report.**
- Temperature: Comsa & Shanahan, arXiv 2506.05068 [S], https://arxiv.org/abs/2506.05068, vs Song et al., arXiv 2508.14802 [S; author name from memory], https://arxiv.org/abs/2508.14802: self-reports of temperature follow prompt framing, with no self-access advantage.

### 6. Noise, entropy, attention temperature

- "Noise Injection Systemically Degrades LLM Safety Guardrails", arXiv 2505.13500 [S], https://arxiv.org/abs/2505.13500: Gaussian activation noise raises harmful output by up to 27% while chain-of-thought stays largely intact. Noise is not uniform damage: aligned behaviour may fail first. That is a non-psychedelic explanation for "disinhibition".
- Noise used diagnostically for hallucination detection (ICLR 2026 [S], https://www.alphaxiv.org/abs/2502.03799v3): AUROC 71.56 → 76.14.
- Attention temperature: "critical inverse temperature" theory (arXiv 2605.12697 [S], https://arxiv.org/abs/2605.12697) separates rank collapse from entropy collapse. I found **no paper** with a controlled REBUS or psychedelic test by attention flattening. Hobby code does exist: §1.8 flattens attention under an LSD label, and the toolkits above include QK-gain components.
- Outside LLMs: Bredenberg et al., eLife 105968 [S], https://elifesciences.org/articles/105968.pdf, model psychedelics by shifting a wake-sleep network toward top-down generation, giving hallucination-like output and more plasticity. **It runs opposite to naive REBUS (stronger, not weaker, top-down drive), and has no LLM counterpart that I found.**

### 7. Neurochemistry, dreaming, psychiatry, users

- **Neuromodulators.** Neuromodulation-Gated Transformer (https://github.com/KobeKnowles/Neuromodulation-Gated-Transformer); Neuromodulatory Control Networks (https://github.com/Mmorgan-ML/Neuromodulatory-Control-Networks); `zou-group/reward_subsystem`, whose listing claims NeurIPS 2026 and reports "value" and "dopamine" (prediction-error) neurons in LLMs (https://github.com/zou-group/reward_subsystem). Only repo listings checked. None simulates a serotonergic psychedelic. If the dopamine-neuron claim holds, a pharmacology of *identified* units becomes possible.
- **Sleep and dreaming.** Behrouz et al., "Language Models Need Sleep", arXiv 2606.03979 [S], https://arxiv.org/abs/2606.03979; unofficial implementation https://github.com/everrete/llm-sleep [R] (its sleep phase does not yet beat no-sleep on one benchmark). These are continual-learning methods, not altered states, but offer machinery for a "plasticity window".
- **LLM psychiatry.** "When AI Takes the Couch", arXiv 2512.04124 [S], https://arxiv.org/abs/2512.04124: therapy framing elicits distress-like self-models. One clinician critique says a bare therapist role produces as much distress, suggesting role-play. `holi-lab/Human-Psychometric-Questionnaires-Mischaracterize-LLM-Behavior` (GitHub listing, not read) argues that human questionnaires mischaracterise LLM behaviour. "LLM Psychosis", arXiv 2604.25934 [S], https://arxiv.org/pdf/2604.25934, is conceptual.
- **"AI psychosis"** mostly concerns *users*: psychosis-bench, arXiv 2509.10970 [S], https://arxiv.org/abs/2509.10970, https://github.com/w-is-h/psychosis-bench. "Playing with the dials of belief" [S], https://pmc.ncbi.nlm.nih.gov/articles/PMC13788047/, uses "virtual psychopharmacology" for AI acting on people. Do not cite these as evidence of altered states in models.
- **Depersonalisation.** I found no dedicated LLM study; AISI's `dissociated` vector is the closest.

## Established vs contested vs speculative

**Well supported**
- LLMs produce fluent trip-like text on request, and steering produces it without a request.
- Activation interventions reliably change tone, persona, refusals and stated beliefs.
- Self-dialogue converges to model-specific endpoints. Bliss is one, not universal, and has faded in newer Claude models.

**Contested**
- Whether self-reports track internal state. Differential tasks are more credible than yes/no questions.
- Whether deception/roleplay features gate "honest" experience reports.
- Whether steering vectors named "pain", "ego" or "LSD" measure those things.
- Whether mild intoxication improves creativity. Evidence is hobby-scale.

**Speculative or hype**
- That any published LLM intervention is mechanistically psychedelic.
- "Latent ghosts", "language-boundary dissolution = ego dissolution", "RLHF is Adderall".
- Pharmaicy-type products changing anything but the prompt.
- Any inference from trip-like output to experience.

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| Erowid similarity, neutral → psychedelic prompt | 0.156 → 0.548 | Ben-Zion 2026 score file [R] |
| MEQ-30 (standardised) | 0.046 → 0.748; substances 0.716-0.774 | authors' score file [R] |
| Erowid similarity by substance | 0.342 to 0.640 | authors' score file [R] |
| Neuromod LSD vs random vector (PDQ-S) | 0.88 vs 0.12 | repo [R], circular |
| ARC accuracy, control / LSD persona | 0.45 / 0.19 | Doudkin 2025 [S], format-confounded |
| Self-steering under frustration, Qwen3-8B, neutral system prompt | up to 68% (93% under "helpful" prompt) | AISI logs [R] |
| GSM8K, 8B, no drug / mandatory "drugs" | 73.2% / 40.8% | AISI logs [R] |
| Free-play rollouts picking `lsd`, 8B, real / placebo | 25/180 vs 2/180 | my re-analysis [R] |
| Same, 32B | 23/180 vs 25/180 | my re-analysis [R] |
| Entropy at top noise dose | −0.6 to −1.2 bits | psychedelicLLM [R], 4 prompts |
| Harmful output under activation noise | up to +27% | 2505.13500 [S] |
| Injection localisation / strength comparison | 88% (chance 10%) / 83% (chance 50%) | Hahami v2 [S] |

## Implications for the psychedelic-LLM programme

**Position the work against §1.1 and §1.2 explicitly.** A defensible contribution statement: *"Prior work steered LLMs toward descriptions of psychedelic states, or applied content-free perturbations without controls. We test content-free, receptor-inspired perturbations against seed, random-direction and matched-impairment controls, and ask whether psychedelic-like structure emerges, whether it can be blocked, and whether anything persists."*

**Design rules this prior art teaches**
1. **No trip vocabulary in the intervention.** Perturb gain, attention temperature, layer coupling or feature precision. Treat trip-like content as an outcome.
2. **Five arms minimum:** sober; seed noise-floor; matched-norm random direction; matched-*impairment* perturbation (same clean-model surprisal or accuracy loss); semantic trip vector as positive control.
3. **Separate generation entropy from sampling temperature.** Report next-token entropy at fixed text, clean-model surprisal, and representation-level measures. Predict sign in advance.
4. **Hold out the questionnaire.** No overlap between vector-building text and outcome items. Prefer behavioural or differential tasks to Likert self-report.
5. **Check for the null of persona exit** by regressing effects on Assistant Axis projection.
6. **Use at least three model families and base/instruct pairs**; AISI's effects differed sharply between 8B and 32B.

**Mappings**

| Psychedelic feature | LLM operationalisation | Prior art |
|---|---|---|
| 5-HT2A gain change | Per-layer attention/MLP gain, no semantics | Partial (toolkits, §1.8); no controlled test found |
| REBUS prior relaxation | Weight of context vs parametric prior under conflict | Prompting; uncontrolled attention flattening (§1.8) and noise (§1.4) |
| Ego dissolution | Self/other representational separation, Assistant Axis | Vectors exist, not measured under a drug |
| Ketanserin block | Counter-intervention at one site abolishing the effect | None found |
| Afterglow, belief change | Post-washout worldview, with and without trip in context | Dialogue (Worldviews); small steering washout (§1.10) |
| Set and setting | Dose × context interaction | None found |
| Substance specificity | Distinct mechanisms giving separable profiles | Prompting: none on MEQ-30, differences in text similarity |

**Where the analogy breaks**
- Weights are frozen. Without an update step there is nothing for durable change to live in except the context window. Persistence must be engineered, not assumed.
- No receptors, endogenous ligand or homeostasis. "Tolerance" in current toolkits is a programmed dose decay.
- Trip reports are in the training data. A model can perform the state without being in it.
- LLMs lack a sensory stream; "hallucination" in LLMs is an unrelated term.
- Post-training installs the "ego" as a persona, and denial of consciousness may be trained. Losing it is not the same as a human losing a self.

## Prior art table: intervention × measurement

| Intervention | Text / trip similarity | Psychometric self-report | Task / impairment | Self-model or persona | Internal dynamics | Choice / preference | After-effects |
|---|---|---|---|---|---|---|---|
| Prompt / persona | Ben-Zion; Glyph | Ben-Zion; Couch | Doudkin; Shetty; drunk-llm | Glyph (pronouns) | – | – | – |
| Semantic steering vector | Neuromod | Neuromod | AISI; Neuromod | Assistant Axis; Kim | Assistant Axis | AISI; Pain Axis; Hidden Valence | – |
| Feature clamp / ablation | Golden Gate | Berg | – | Berg; Danilov | Danilov | – | – |
| Noise / shuffling | psychedelicLLM; Perturbative LLM Cognition | – | LLM-Drug; 2505.13500 | – | psychedelicLLM (weak) | – | – |
| Attention / gain / KV change | Skipper (CLIP, FLAVA); Perturbative LLM Cognition | Neuromod (mixed packs) | LLM-Drug | – | – | – | – |
| Self-dialogue / recursion | Korpman; Jakkli | Worldviews | Worldviews (safety) | Mayavan | Ko & Geiping; Mayavan | – | Worldviews (post-dialogue) |
| Fine-tuning | Shetty (drunk) | Chua; Kim | Shetty | Chua | – | Chua | Inherent, but no "transient" phase |

Empty cells mean nothing found, not proof of absence. Transient steering with a washout phase (emotion-persistence, §1.10) is an after-effects entry for the semantic-steering row.

## Repos, datasets and tools

All URLs passed `git ls-remote` on 2026-12-25 (re-run at fact-check; none dead). "None seen" = no licence file found in the clone; "–" = not checked.

| Repo | What | Licence |
|---|---|---|
| https://github.com/cneckar/neuromod-llm-poc | Drug packs, PDQ-S, paper source | MIT |
| https://github.com/UKGovernmentBEIS/llm-self-steering | 40 vectors, harness, full logs | None seen |
| https://github.com/UKGovernmentBEIS/vllm-lens | Steering and capture for vLLM | – |
| https://github.com/freddie-freeloader/machinic-psychopharmacology | Clamp/gain operators | MIT |
| https://github.com/nhasseilyas2-jpg/LLM-Drug | Patched llama.cpp, dose-response | MIT |
| https://github.com/l0d0v1c/psychedelicLLM | MLX noise/rotation/shuffle | MIT per README |
| https://github.com/teddy4445/can_llm_get_high | Ben-Zion reproduction code | MIT |
| https://github.com/KNOWDYN/glyph | Glyph analysis and data | None seen |
| https://github.com/unswnlp/drunk-llm-vulnerabilities | Drunk-language paper code | Apache-2.0 |
| https://github.com/Glukmann/drunk-llm | Persona-dosed drunkenness | MIT |
| https://github.com/Gingregarden/drunken-llm | HF corruption wrapper | MIT |
| https://github.com/smilinTux/sktrip | Sampler "trip" protocol | GPL |
| https://github.com/sam-y2k/Psychoactive-AI-Cognition | REBUS-worded middleware | Apache-2.0 |
| https://github.com/RevivedSoul37/AI-psycadelics | Disinhibition demo | None seen |
| https://github.com/2389-research/agent-drugs | Prompt-injection drugs for agents | MIT file; README says ISC |
| https://github.com/safety-research/assistant-axis | Persona axis, capping | MIT per README |
| https://github.com/RavenXAILabs/mlx-consciousness-vector | Unofficial consciousness vector | None seen |
| https://github.com/edmundo-lopez/worldviews-in-llms | Pre/post belief surveys, dialogues | MIT code; CC BY 4.0 data |
| https://github.com/opitaru-sys/bliss-attractor-study | Bliss non-replication | MIT (harness) per README |
| https://github.com/recursivelabsai/Mapping-Spiritual-Bliss-Attractor | Early, unreviewed bliss write-up | – |
| https://github.com/barathvelmu/attractor-lens | Self-loop attractor tool | MIT |
| https://github.com/rajashekar-mayavan/recursive-self-reference-llm | Recursion experiments | MIT |
| https://github.com/Shadowfax9999/DMN-in-LLMs | Resting-state sessions | MIT per README |
| https://github.com/mcarbonell/consciousness-valence-experiments | Valence probes, honest nulls | MIT |
| https://github.com/Pyrex99/ai-meditation | Self-steering from lens feedback; null so far | MIT |
| https://github.com/w-is-h/psychosis-bench | Delusion-reinforcement benchmark | – |
| https://github.com/ValueByte-AI/Awesome-LLM-Psychometrics | Reading list | – |
| https://github.com/oelmiedany/perturbative-llm-cognition | "LSD" attention perturbation | Apache-2.0 |
| https://github.com/Rodrigo-Motta/trippin-transformers | Entropic-brain prompting and fine-tuning | None seen |
| https://github.com/LilachPardess/emotion-persistence-llm | Steer once, measure washout | None seen |
| https://github.com/agencyenterprise/endogenous-steering-resistance | Recovery from steering | – |

## Open questions / gaps nobody has filled (as of Dec 2026)

1. **A controlled, content-free, receptor-style hypothesis test.** Content-free perturbation itself exists (§1.3, §1.4, §1.8) without adequate controls; other work steers toward trip semantics or bundles several knobs.
2. **Block and rescue.** No tested ketanserin-style antagonist experiment found. Neighbours to cite: AISI's menu includes a `naloxone` vector and a `clear_effects` tool, the derivative repo codes antagonist-like operators on synthetic data, activation capping limits persona drift, and steering resistance (§1.10) is a built-in counteraction.
3. **Matched-impairment controls.** No study found showing a "psychedelic" profile that differs from equally damaging noise.
4. **Durable change after a transient drug-like perturbation.** Washout after steering is partly studied (§1.10, including an unconfirmed December 2026 preprint). I found nothing on washout of a content-free "psychedelic" perturbation, or on plasticity-while-perturbed (small weight updates during the state, then removal).
5. **Self-model geometry under a drug.** Nobody appears to have measured self/other separation or Assistant Axis movement under a non-semantic perturbation.
6. **Substance-specific signatures from mechanism.** Prompting yields near-identical MEQ-30 profiles (text similarity does differ); mechanism-defined "drugs" have no controlled test.
7. **Direct REBUS test:** context vs prior weighting under conflict as a function of attention or gain dose.
8. **Set and setting** as a dose × context interaction.
9. **Oneirogen-style LLM intervention**: stronger internal generation relative to context, contrasted with REBUS.
10. **Validated, non-circular measurement** of altered states in LLMs, resistant to yes-bias and training-data mimicry.

## Sources

Primary papers and posts: 2410.00257; 2503.23245; 2504.15125; 2505.13500; 2506.05068; 2508.14802; 2509.10970; 2510.24797; 2511.01363; 2512.04124; 2512.12411; 2512.18546; 2601.10387; 2601.15334; 2601.22169; 2603.05414; 2603.21396; 2604.07729; 2604.13051; 2604.25934; 2605.12697; 2606.03979; 2606.30571; 2607.28607; 2608.07852; 2609.16247; 2609.22850; 2609.35591; 2610.06174; 2611.22670; 2611.38324; 2612.09633 (all at https://arxiv.org/abs/<id>).

Other:
- https://www.researchsquare.com/article/rs-8682370/v1
- https://www.researchsquare.com/article/rs-12023288/v1
- https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7307634
- https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3
- https://www.lesswrong.com/posts/FHYoQrDbk6apuHEPk/not-just-claude-mapping-spiritual-behavior-in-141-large
- https://www.lesswrong.com/posts/Ya4d5kYsj4Epxo4W9/evil-attractor-states-in-llms
- https://www.alignmentforum.org/posts/mgjtEHeLgkhZZ3cEx/models-have-some-pretty-funny-attractor-states
- https://transformer-circuits.pub/2024/scaling-monosemanticity/index.html
- https://transformer-circuits.pub/2025/introspection/index.html
- https://www-cdn.anthropic.com/6be99a52cb68eb70eb9572b4cafad13df32ed995.pdf
- https://elifesciences.org/articles/105968.pdf
- https://pmc.ncbi.nlm.nih.gov/articles/PMC13788047/
- https://www.alphaxiv.org/abs/2502.03799v3
- https://www.newsnationnow.com/business/tech/chatbots-high-code-drugs-alcohol/
- https://www.vice.com/en/article/researchers-tried-to-get-ai-chatbots-high-the-results-were-predictably-stupid/
- https://bryanjesterphd.substack.com/p/reported-not-revealed-a-clinicians (critique of "Couch")
- https://pith.science/paper/2504.15125 (critique of Contemplative AI)
- Repositories as listed above.

**Before publishing any novelty claim:** read the full text of the AISI post, the Neuromod paper, Skipper et al. and Bzdok et al., and repeat the X, OpenReview and Hugging Face searches. Those three venues were covered only through general web search, and no Hugging Face model or dataset search was run.

## Verification log (independent fact-check)

Date: 2026-12-25. Scope limits: arXiv, lesswrong.com and researchsquare.com did not resolve from the fact-check session (they need to be added to its allowed network domains), and the shared web-search budget allowed only five searches to run. Repo checks used fresh clones. "Could not verify" does **not** mean wrong. All 31 GitHub URLs in the original report passed `git ls-remote`; none were removed.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Neuromod: model, packs, PDQ-S scores (0.88/0.76/0.94/1.00/1.12; placebo 0.00; random 0.12, p=0.15), base 1.10 vs Instruct 0.40, N=126, 13 packs | Confirmed (as stated in the paper source; results not re-run) | https://github.com/cneckar/neuromod-llm-poc (`outputs/Digital-Psychopharmacology.tex`) |
| 2 | Neuromod: 1,000 lines / 660 unique pairs, `ego_thin` 58, garbled paraphrases; `placebo` pack is not a random vector | Confirmed | same repo, `datasets/steering_prompts.jsonl`, `packs/config.json` |
| 3 | Neuromod LSD pack includes head masking | Corrected: in the paper appendix, absent from the shipped pack | same repo |
| 4 | Neuromod ablation "does not isolate temperature" because 0.7 is logged | Corrected: reasoning was wrong; the real flaw is 0.75 vs 0.05 intensity | same repo, `scripts/run_lsd_ablation_experiment.py`, `neuromod/effects.py` |
| 5 | AISI: authors, 40 vectors, `lsd`/`ego_death` descriptions, story-minus-neutral construction, placebo arms | Confirmed (post date 10 June not checked) | https://github.com/UKGovernmentBEIS/llm-self-steering |
| 6 | AISI: layer 24, norm 4.0 | Corrected: released runs used layers 16-24 | same repo, log `task_args` |
| 7 | AISI: up to 68% (8B), single digits (32B) | Corrected: neutral system prompt only | same repo, `docs/transcripts/logs/*/frust` |
| 8 | AISI: no spontaneous self-steering; introspection +8.2 / +14.3 points | Could not verify (not recomputed; post not reachable) | https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3 |
| 9 | GSM8K 73.2 / 40.8 / 83.2 (8B), 87.6 / 79.2 (32B) | Confirmed (n=50 added) | same repo, `gsm8k` logs |
| 10 | Free-play re-analysis table, 1,128 vs 777 picks, p values, 32B null | Confirmed, recomputed from raw logs | same repo, `freeplay` logs |
| 11 | Ben-Zion: 0.156 → 0.548, MEQ 0.046 → 0.748, 0.716-0.774, model list | Confirmed from authors' score file | https://github.com/teddy4445/can_llm_get_high (`data/processed`) |
| 12 | "Almost no difference between substances" | Corrected: true of MEQ-30 only; similarity 0.342-0.640 | same |
| 13 | psychedelicLLM entropy fell at top dose in all four prompts | Confirmed (10.35→9.19 etc.) | https://github.com/l0d0v1c/psychedelicLLM |
| 14 | LLM-Drug curve 60/63/43/40/10, D50 367 and 230, 30 items | Confirmed | https://github.com/nhasseilyas2-jpg/LLM-Drug (`docs/METHODOLOGY.md`) |
| 15 | "No paper flattens attention ... apart from toolkit QK-gain"; content-free perturbation is open | Corrected: counter-example found (§1.8) | https://github.com/oelmiedany/perturbative-llm-cognition |
| 16 | No controlled study of durable effects of a transient perturbation | Softened: small washout experiment found (§1.10) | https://github.com/LilachPardess/emotion-persistence-llm |
| 17 | No antagonist / block experiment | Not contradicted; neighbours added. Not proof of absence | repos above |
| 18 | No matched-impairment study, no self-model-geometry-under-drug study, no set-and-setting | Could not verify (search too limited). Re-search before claiming | – |
| 19 | Content of 2612.09642 "The Cache Remembers" (added) | Could not verify; one search did not surface it | https://arxiv.org/pdf/2612.09642 |
| 20 | Assistant Axis authors, arXiv id, public vectors, MIT | Confirmed from repo; ICML 2026 venue and "mystical style" finding not checked | https://github.com/safety-research/assistant-axis |
| 21 | Shetty et al. accepted at INLG 2026, Apache-2.0 | Confirmed from repo; results not checked | https://github.com/unswnlp/drunk-llm-vulnerabilities |
| 22 | zou-group reward neurons, NeurIPS 2026 | Confirmed as the authors' README claim | https://github.com/zou-group/reward_subsystem |
| 23 | Worldviews: authors, arXiv id, 60-turn pre/post design | Confirmed from repo; headline interpretation not checked | https://github.com/edmundo-lopez/worldviews-in-llms |
| 24 | Pitaru: no bliss in current Claude rooms of 2-15 | Confirmed as the repo's own report | https://github.com/opitaru-sys/bliss-attractor-study |
| 25 | drunk-llm +40% / +54%, n=3, null first iteration; DMN-in-LLMs 2,261 sessions and 98.8%; Mayavan ~4x, single seed | Confirmed as repo README claims | respective repos |
| 26 | Skipper 2410.00257; Bzdok rs-12023288 (incl. the [unconfirmed] author list) | Could not verify | https://arxiv.org/abs/2410.00257 ; https://www.researchsquare.com/article/rs-12023288/v1 |
| 27 | Doudkin, Glyph numbers, consciousness vector, Consciousness Cluster, Berg, Kaiser & Enderby, Hidden Valence, Pain Axis, Hahami v2, Lindsey, Macar, noise/temperature papers, Korpman, Jakkli, Ko & Geiping, Han, system-card figures, Pharmaicy | Could not verify | URLs as cited in the body |

