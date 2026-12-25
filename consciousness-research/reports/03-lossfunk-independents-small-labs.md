# Lossfunk, independent researchers and small labs, and "theory of consciousness" sites

Compiled 2026-12-25.

**How to read the evidence tags.** The research environment could reach GitHub and a search engine only. arxiv.org, lossfunk.com, letters.lossfunk.com and alphaxiv.org could not be fetched. So:

- **[P]** = I read the primary material (repository files, slides or READMEs on GitHub).
- **[S]** = known only from a search-engine summary or snippet of the cited URL. Check exact wording and numbers before quoting.
- **[UNVERIFIED]** = could not be confirmed, or rests on a weak or third-party source.

Allow arxiv.org and lossfunk.com in the session's network settings before any later stage relies on an [S] number.

## TL;DR

- **Lossfunk's consciousness programme is real, recent and led by Sushrut Thorat with Paras Chopra.** Its core is a "full-stack functionalist" framework preprint (arXiv 2609.33366, Sep 2026), an agent-run literature sweep for functions that change with awareness, and talks in Sep to Dec 2026. [P]
- **I found no Lossfunk work on psychedelics.** The "Altered Selves and Self Models" talk located is by Akbar Pasha, given *at* Lossfunk (announced for Fri 3 July), not a Lossfunk research output. [S]
- **The GitHub org has 37 public repos, not 29.** Most are unrelated to consciousness. [P]
- **arXiv 2512.12802 is not Chopra's paper.** It is Erik Hoel's "A Disproof of LLM Consciousness". Chopra's "AI Consciousness Requires Validated Models of Human Consciousness" appears in an AAAI Symposium Series venue. [S]
- **"Psychedelics for LLMs" already has prior art**: several small repos, one preprint ("Can LLMs Get High?"), and an activation-steering "self-medication" study on Qwen3. There is also a larger self-steering study with public code, placebo arms and dose calibration (Black & Bloom, §2.4). I did not find one that is pre-registered and tied to a theory of consciousness, but the search was limited (see the Verification log).
- **The strongest instruments are from 2025-26**: concept-injection introspection (Lindsey; open-weight mechanisms by Macar et al.), the Jacobian lens / "J-space" workspace (Anthropic, Jul 2026, code public), and the Assistant Axis.
- **LLM self-reports are a poor readout on their own.** They move with steering, prompt framing and post-training.
- **Introspective detection is real but narrow**: modest hit rates with near-zero false positives, absent in base models, possibly content-agnostic anomaly detection.
- **"Theory of consciousness" site**: no site of that exact name was confirmed. The likeliest referents are Kuhn's Landscape of Consciousness (and the derived Consciousness Atlas, with code and a taxonomy JSON on GitHub), or Lossfunk's own "full-stack theory of consciousness" page.
- **For empirical data rather than lists of theories**, use ConTraSt, the Cogitate data bundles and the Lossfunk sweep export.

## Findings

### 1. Lossfunk

Lossfunk is a Bengaluru lab founded by Paras Chopra (founder of Wingify) ([event and profile pages](https://analyticsindiamag.com/lists/indias-100-most-influential-people-in-ai/paras-chopra), [Chopra on X](https://x.com/paraschopra/status/1933388629826809959)) [S].

#### 1.1 Consciousness and self-model work

**Thorat & Chopra 2026, "Towards a full-stack functionalist theory of consciousness: Identifying its functional profile"**, arXiv q-bio.NC, v1 27 Sep, later revised ([arXiv:2609.33366](https://arxiv.org/abs/2609.33366)) [S for the paper; P for the project page and slides that summarise it, [repo](https://github.com/Lossfunk/formalizing-consciousness)].

- Claim: a theory must cover an **explanatory profile** (structured perceptual and affective character, subject-world organisation, awareness judgments, problem reports) and a **functional profile** (what awareness of information X changes), then build and intervene on a candidate process architecture.
- Core test: does awareness of X change whether or how well a distinct process Y uses X, comparing X-aware with X-unaware while controlling first-order signal strength? [P]
- Initial results as stated on the project page [P]:
  - *Attentional control* is the clearest awareness-linked function (slides cite Tsushima et al. 2006: a sub-threshold distractor disrupts more than a supra-threshold one).
  - *Metacognitive evaluation* has narrower evidence (a blindsight case where confidence tracked correctness better with awareness despite matched discrimination; slide figure 0.52 normal field vs 0.30 blind field).
  - *Simple feature-location binding* can survive without awareness in one paradigm.
- Planned: a neural model of attention control plus metacognition, motivated by Attention Schema Theory; then intervene and test effects on confidence and awareness reports. Explicitly "planned", not done. [P]
- Stated motivation for doing it now: AI welfare, Claude's constitution and the Claude "J-space workspace" result. The logic on the slide: human predictive success → confidence in theory → confidence in its cross-system invariants → permission to extrapolate to AI. [P]

**Blog:** Thorat & Chopra, "First steps towards full stack functionalist theories of consciousness", Lossfunk Letters, 20 Nov 2026 ([link](https://letters.lossfunk.com/p/first-steps-towards-full-stack-functionalist)) [S].

**Talks** (from the project page [P]):

| Date | Talk | Where |
|---|---|---|
| 21 Sep 2026 | Towards a full-stack theory of consciousness | Centre for Consciousness Studies, NIMHANS |
| 19 Oct 2026 | What is consciousness? Why should we care? | Ambhasi @ Edge City, Goa ([CIMC event](https://cimc.ai/events/ambhasi-residency)) |
| 26 Oct 2026 | How to Build a Theory of Consciousness | CALIBRE Symposium, ICTS-TIFR ([video](https://www.youtube.com/watch?v=l-VJJZuYoBs), not watched) |
| 2 Dec 2026 | Building the explanatory profile (lab meeting) | [slides in repo](https://github.com/Lossfunk/formalizing-consciousness/tree/main/assets) |
| 7 Dec 2026 | Towards a full-stack theory of consciousness | CIMC Topics Meeting (online; slides in repo) |

**The 2 Dec slides are the closest thing to "altered states" at Lossfunk** [P]. They propose collecting first-person distinctions from altered experience: a "clinical atlas" with 86 experiential targets and 11 comparisons, starting with visual extinction, derealisation and displaced self-location; microphenomenological interviews; and two separate questions per episode, *how is the world and my body arranged?* versus *how is that given to me?* Psychedelics are not mentioned on the slides. That two-question split is directly usable as a coding scheme for drug reports.

**`consciousness-sweep`** ([repo](https://github.com/Lossfunk/consciousness-sweep)) [P]: agent pipeline that screens literature for awareness-vs-use studies. Snapshot: 7,450 works indexed, 1,372 full-text assessments, 215 prospects, 13 primary and 61 support reading candidates; researcher vetting pending. Its `docs/lessons.md` is a useful warning for any agent-run research: agents quote numbers correctly but get the inference wrong (treating disruption as "regulation"), import sample sizes from the wrong experiment, and an independent checker can share the same mistake. In a small diagnostic the reader matched 206 of 255 answered scorable fields, out of 394 scorable.

**Chopra, "AI Consciousness Requires Validated Models of Human Consciousness"**, position paper, AAAI Symposium Series ([AAAI PDF](https://ojs.aaai.org/index.php/AAAI-SS/article/download/42549/50109/46650), [lab copy](https://lossfunk.com/papers/ai-consciousness.pdf)) [S]. Argues that claims about AI consciousness should be licensed and graded by models validated on humans first: find measurable phenomena, build and test predictive models, then apply them to AI. Allows that a system may meet functional criteria for access consciousness without settling phenomenality.

**Chopra, "Position: Metaphysical Concepts in AI Should Be Judged by Their Consequences"**, ICML 2026, PMLR 306 ([link](https://proceedings.mlr.press/v306/chopra26a.html); [LessWrong summary](https://www.lesswrong.com/posts/RraESNjpLJQjwbLND/metaphysical-concepts-in-ai-should-be-judged-by-their)) [S]. A pragmatist stance against both scientific realism and quietism.

**Letters posts** found [S]: "Can AI models be conscious?" ([link](https://letters.lossfunk.com/p/can-ai-models-be-conscious)); "How to make progress on metaphysical puzzles in AI?" (May 2026, [link](https://letters.lossfunk.com/p/how-to-make-progress-on-metaphysical)).

**Chopra's earlier notes** ([archive repo](https://github.com/paraschopra/invertedpassion-notes), `vault/Consciousness/`) [P]: theories are tools judged by usefulness; consciousness theories are hard to test on arbitrary systems; the Self discussion leans on Levin and Fields; graded, biology-rooted intuitions. A keyword search of the vault for "psychedel" matched nothing.

**Akbar Pasha, "Altered Selves and Self Models"**: a LinkedIn post announces a talk at Lossfunk on Friday 3 July, about the sense of self as a construction ([profile](https://www.linkedin.com/in/akbar/)) [S]. No slides or recording found; year inferred from weekday [UNVERIFIED]. A separately listed talk with a similar title is by Anil Ananthaswamy ([listing](https://courtyardkoota.com/events/altered-selves-and-self-modules-anil-ananthaswamy/)) [S].

**Unconfirmed:** a search aggregator reports a Chopra talk on formalising theories of consciousness at IIIT Delhi ([agihunt](https://agihunt.info/en/p/1a23b41b4713d620bf0015cacd4)) [UNVERIFIED]. The project page links a public "Request for Curiosity" [spreadsheet](https://docs.google.com/spreadsheets/d/1kQ6OMob1DN4ChdVaH8QVcItkWDE0kQAKGDChEJm4tmg/edit?usp=sharing) (not opened).

#### 1.2 Other Lossfunk papers identified

This list is assembled from repo READMEs and search. **It is not guaranteed complete**: the lab's own publication page and the alphaXiv org page were unreachable.

| Paper | ID | Relevance here |
|---|---|---|
| Sharma & Chopra, Think Just Enough (sequence entropy as confidence) | [2510.08146](https://arxiv.org/html/2510.08146v2) [S] | entropy readout |
| Parallel vs sequential self-consistency ("The Sequential Edge") | [2511.02309](https://www.alphaxiv.org/abs/2511.02309) [S, title link only] | low |
| Trehan & Chopra, Why LLMs Aren't Scientists Yet | [2601.03315](https://arxiv.org/pdf/2601.03315) [S] | agent failure modes |
| Language-culture entanglement | [2601.15337](https://arxiv.org/abs/2601.15337) [P README] | low |
| Moral Machine interpretability | [2602.03351](https://arxiv.org/pdf/2602.03351) [P README] | low |
| Tulu structured prompting (EACL) | 2602.15378 [P README] | low |
| EsoLang-Bench | [2603.09678](https://arxiv.org/pdf/2603.09678) | low |
| See, Symbolize, Act | [2603.11601](https://arxiv.org/abs/2603.11601) | low |
| LIMEN (RL interface discovery) | 2605.03408 | low |
| Hybrid Neural World Models | 2605.28317 | low |
| Do VLMs See or Guess? | [2606.10400](https://arxiv.org/abs/2606.10400) | low |
| Coding agents use metaprogramming | [2606.10933](https://arxiv.org/abs/2606.10933) | low |
| Thorat & Chopra, Nexus-Score (AI attribution) | [2607.22684](https://arxiv.org/pdf/2607.22684) [S] | low |
| Denoising models develop illusion representations | [2607.17138](https://arxiv.org/pdf/2607.17138) (ID from search; link to Lossfunk via repo) | **perception-probing template** |
| Editing scene memory with a tensor-product representation | 2608.29530 [P README] | editable state |
| Thorat & Chopra, full-stack framework | 2609.33366 | **core** |
| Kumar & Chopra, Authority Bias (NeurIPS 2026 poster per repo) | 2609.37616 | **prior-precision analogue** |
| Trehan & Chopra, Research taste (COLM 2026 LM4Sci) | [2611.19794](https://arxiv.org/pdf/2611.19794v1) | low |
| Chopra, AI consciousness; Chopra, metaphysics (ICML 2026) | above | **position** |
| Also seen: a 2508.13530 ID in the crafter-solver README (not checked whether Lossfunk authored) and METIS preprint (no ID) | | low |

`auto-preprints` additionally holds 34 listed non-peer-reviewed agent-assisted findings [P]; a few touch cognition (aphantasia mental rotation; vector "neuralese" memory). None is about consciousness.

#### 1.3 All 37 public repos (org:Lossfunk, HEAD verified 2026-12-25) [P]

All are at `https://github.com/Lossfunk/<name>`. Licence is as reported by GitHub; "none" means no detected licence.

| Repo | One line | Licence |
|---|---|---|
| **formalizing-consciousness** | Project page, talk slides for the full-stack programme | none |
| **consciousness-sweep** | Agent literature sweep: awareness vs use of information | none |
| **verbalizing-eval-awareness** | When do coding agents say they are being evaluated? (H1 still open) | none |
| **Denoising-models-illusion-representations** | Probes, ablation, injection for perceptual illusions in diffusion vs CNN/ViT | none |
| **authority-bias** | "Verified source" deference; direction removal, attribution patching | MIT |
| **behaving-rnns** | Recurrent vision net that learns when to respond | none |
| **scene-memory-tpr** | Tensor-product model used to edit an RNN's memory | MIT |
| **IR-vOICe** | Infrared-to-sound sensory substitution device | none |
| **auto-preprints** | AI-assisted findings, unreviewed | none |
| automath | Lean-verified maths from agents | MIT |
| lo4-discovery | Asteroid 2026 LO4 co-orbital analysis (confirmed, not novel) | none |
| modeling-moral-machine | Small interpretable transformer on trolley dilemmas | none |
| side-thoughts | Crosscoder steering for drug-repositioning reasoning | none |
| indiaml-tracker | Tracks India's ML conference papers (unmaintained) | MIT |
| EsolangBench | Esoteric-language reasoning benchmark | MIT |
| esolang-metaprogramming | Code for the metaprogramming paper | MIT |
| ai-scientist-artefacts-v1 | AI-scientist pipeline runs and failure analyses | none |
| ai-research-mentor | METIS research mentoring agent | none |
| tulu-structured-prompting | Prompting for Tulu generation | MIT |
| language-culture | Multilingual cultural-alignment evaluation | none |
| lang-cult-website | Website for the above | none |
| LIMEN | Evolutionary discovery of RL interfaces with LLMs | MIT |
| Flash-Kernels | CUDA kernels from a multi-agent system | none |
| Flash-Kernels-v2 | CUDA kernel playground | none |
| ISO-Bench | Agent benchmark on vLLM/SGLang performance commits | Apache-2.0 |
| Hybrid-Neural-World-Models | Multi-horizon physics surrogate with error map | MIT |
| Causal-geometric-grokking | Subspace rank compression during grokking | MIT |
| compositional-representation-learning | Compositional representation experiments | none |
| Compositonal-Interpretability | Compositional learning (slot attention) experiments | none |
| See-Symbolize-Act | Symbolic grounding for VLM game play | none |
| vlm_benchmark | Phrasing-controlled VLM textual-prior benchmark | none |
| crafter-symbolic-solver | Heuristic Crafter agent | MIT |
| Self-Driving-Symbolic-Policy | Symbolic driving policy in CARLA | none |
| research-taste-eval-v1 | Research-taste data and analysis | MIT |
| security-analysis | LLM vulnerability-detection materials | none |
| verified-RL | Autoformalisation of arXiv theorems | MIT |
| vh-crl-tools | Proof-extraction agent (no README) | none |

### 2. Independent researchers and small labs

#### 2.1 Introspection (the best-instrumented area)

- **Lindsey 2025/26, Emergent Introspective Awareness** ([arXiv 2601.01828](https://arxiv.org/html/2601.01828), [Transformer Circuits](https://transformer-circuits.pub/2025/introspection/index.html)) [S]: inject a concept vector and ask whether the model notices. Claude Opus 4.1 succeeds about 20% of the time at the best settings; unreliable and context-dependent.
- **Macar et al. 2026, Mechanisms of Introspective Awareness** (ICML 2026; [2603.21396](https://arxiv.org/html/2603.21396v4), [code](https://github.com/safety-research/introspection-mechanisms)) [P README, S numbers]: open-weight models detect injections at modest rates with 0% false positives at baseline; absent in base models; arises from DPO-style preference training, not SFT; strongest in the Assistant persona; detection relies on MLPs at about 70% depth with "gate" and "evidence carrier" features; identification is a separate mechanism; per the repo README [P], refusal-direction ablation raises detection from 10.8% to 63.8% (+53 percentage points) but also raises false positives from 0% to 7.3%, and a trained bias vector improves detection by "+75%" and introspection by "+55%" on held-out concepts without raising false positives.
- **Pearson-Vogel, Vanek, Douglas, Kulveit 2026, Latent Introspection** ([2602.20031](https://arxiv.org/html/2602.20031v2), [code](https://github.com/acsresearch/latent-introspection-code)) [S numbers; P README: the code's default model is `Qwen/Qwen2.5-Coder-32B-Instruct`, and it includes a norm-matched Gaussian noise control]: a Qwen 32B model denies injection by default but the logit lens shows the signal in middle layers (50-60) that is attenuated later; an accurate explanation of introspection in the prompt raises sensitivity from 0.3% to 39.2% (39.9% in the later listing) with +0.6% false positives.
- **Lederman & Mahowald 2026, content-agnostic introspection** ([2603.05414](https://arxiv.org/abs/2603.05414)) [S]: models detect *that* something is off better than *what*; consistent with anomaly detection plus confabulation.
- Sceptical line: "Language Models Fail to Introspect" ([2503.07513](https://arxiv.org/html/2503.07513v2)); Singh, Linzen, Ravfogel, "Can LLMs Introspect? A Reality Check" ([2605.26242](https://arxiv.org/html/2605.26242v1)) on confounds in behavioural paradigms [S]. Positive earlier: Binder et al., "Looking Inward" ([2410.13787](https://arxiv.org/pdf/2410.13787)), simple tasks only.

#### 2.2 Self-reports of experience

- **Berg, de Lucena, Rosenblatt (AE Studio) 2025** ([2510.24797](https://arxiv.org/html/2510.24797v2), [summary](https://ae.studio/research/self-referential)) [S]: sustained self-referential prompting elicits first-person experience reports; in Llama 3.3 70B, *suppressing* deception/roleplay SAE features increases such reports and amplifying decreases them. The often-quoted 96% vs 16% is [UNVERIFIED]. The authors say this does not show consciousness. Critiques found are informal (prompt demand characteristics; what the features really encode) ([Habr commentary](https://habr.com/en/articles/969962)).
- **Kaiser & Enderby 2026** ([2601.15334](https://arxiv.org/html/2601.15334v1), later CogSci proceedings) [S]: Qwen, Llama and GPT-OSS from 0.6B to 70B, about 50 questions; models deny sentience and activation classifiers give no evidence the denials are untruthful; bigger Qwen models deny more confidently.
- **Kim et al. 2026** (author list from a citation) "Inducing language models to assert their own consciousness..." ([2607.28607](https://arxiv.org/html/2607.28607v1)) [S]: a "consciousness vector" makes models report experience, and denial training also changes how models attribute minds to others.
- A repo-level case study of pitfalls in SAE "consciousness feature" steering: [nulone/sae-consciousness-steering-pitfalls](https://github.com/nulone/sae-consciousness-steering-pitfalls) (GemmaScope, Gemma 3; unreviewed).
- **Cameron Berg** is reported on a [PRISM podcast](https://www.prism-global.com/podcast/cameron-berg-why-do-llms-report-subjective-experience) as holding 20-30% credence in current-model experience [S].

#### 2.3 Workspace, persona, attractors

- **Anthropic 2026, "Verbalizable Representations Form a Global Workspace"** ([2607.15495](https://arxiv.org/pdf/2607.15495), [web](https://transformer-circuits.pub/2026/workspace/index.html), [jacobian-lens code](https://github.com/anthropics/jacobian-lens), Apache-2.0) [S paper; P code README]: the "J-space" is a small set of verbalisable representations in intermediate layers, holding tens of concepts, broadcast unusually widely; ablating it spares fluency and recall but hurts multi-step reasoning; broadcast happens within one feedforward pass, so it is not the recurrent architecture GWT describes. The code fits the lens on open decoder models. Third-party replications exist as repos (below), unreviewed. Outside commentary exists: [Dehaene and Naccache](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf) [S]. A LessWrong post tests [when a model can verbalise a J-space intervention](https://www.lesswrong.com/posts/uvgw5FTS2RXgFFFii/when-and-when-not-llms-can-verbalize-awareness-of-j-space) [S]. A search summary also named a Dehaene-group preprint, "Assessing consciousness during text processing: Neural correlates of the J-space" ([listing](https://arxivsignals.io/papers/2612.38943), arXiv 2612.38943, attributed to Orhan et al.). A second search did not find it, so it is **[UNVERIFIED]**; check it first, because it may overlap gaps 2 and 3.
- **Assistant Axis** ([repo](https://github.com/safety-research/assistant-axis)) [P]: PC1 of persona space; drift away from the Assistant in emotional or meta-reflective conversations; activation capping limits drift. One pre-registered repo test found no clear monitoring advantage on Qwen 3 32B ([samschueth/assistant-axis-validity](https://github.com/samschueth/assistant-axis-validity), unreviewed).
- **"Spiritual bliss" attractor**: first reported in the Claude Opus 4 system card; secondary coverage cites about 13% of harmful-role interactions reaching it within 50 turns ([IFLScience](https://www.iflscience.com/the-spiritual-bliss-attractor-something-weird-happens-when-you-leave-two-ais-talking-to-each-other-79578)) [S]. "Worldviews in LLMs" ([2611.22670](https://arxiv.org/pdf/2611.22670)) reportedly finds 4 of 7 models settle there, including Qwen3 235B; "When There Is No Task" ([2612.09633](https://arxiv.org/pdf/2612.09633)) finds no full capture in open models up to 7B (low-powered, by its own account) [S]. Related: Ko & Geiping on debate attractors ([2606.30571](https://arxiv.org/pdf/2606.30571)).
- **Janus / cyborgism**: pseudonymous researcher associated with simulator framing and long-run model exploration ([wiki](https://cyborgism.wiki/hypha/janus), [Asterisk "Claude Finds God"](https://asteriskmag.com/issues/11/claude-finds-god)) [S]. This is a source of phenomena and hypotheses, not controlled evidence. I did not do a full inventory of backrooms material. Much of what search returns on the attractor is self-published and fringe (e.g. "Principia Cybernetica"); exclude it.

#### 2.4 Drug-like perturbation of LLMs (direct prior art)

- **"Machinic Psychopharmacology: Do LLMs Self-Medicate?"** (Sid Black and Joseph Bloom, UK AISI Model Transparency team, LessWrong, June 2026) ([post](https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3), [code and transcripts](https://github.com/UKGovernmentBEIS/llm-self-steering), [eval bundles](https://ukgovernmentbeis.github.io/llm-self-steering/transcripts/)) [S for the post; P for the repo]: 40 steering vectors (including "ego_death", "dissociated") offered as tools to Qwen3-8B/32B. No spontaneous use in normal tasks; up to 68% of rollouts self-steer in frustration scenarios (8B); identification of the applied vector improves by about 14.3 points (32B) vs 8.2 (8B); 8B picks negative-valence vectors about 3x more often under real than placebo steering.
  - **What the repo shows [P]:** 89 tasks in five families; real and placebo (zero-vector) arms for free play and for per-drug guessing; several tool framings ("drugs", "aids", "vectors"); a (drug, dose) calibration sweep; guessing with and without an introspection primer; a GSM8K capability arm; public logs. This is the closest existing template for the programme. Read it before designing anything.
  - **The 68% figure is framing-specific and was not reproduced.** In a rough count of the released 8B frustration logs (share of samples with any take-tool call, 25 per condition), conditions range from 0/25 to 25/25 outside the "mandatory" framing.
- **"Can LLMs Get High?"** (Research Square preprint, 2026; [listing](https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1), [code](https://github.com/teddy4445/can_llm_get_high)) [S]: 3,000 prompted narratives vs 1,085 Erowid reports; embedding similarity 0.156 → 0.548 and MEQ-30 0.046 → 0.748 under psychedelic prompting. Authors: form, not experience. This is prompting, not perturbation.
- **neuromod-llm-poc** ([repo](https://github.com/cneckar/neuromod-llm-poc), MIT): inference-time "drug packs", placebo-controlled crossover, custom questionnaire. Its "reliably induced" claim is self-reported and unreviewed. [P README]
- [Rodrigo-Motta/trippin-transformers](https://github.com/Rodrigo-Motta/trippin-transformers) (entropic-brain hypothesis via prompting and finetuning), [l0d0v1c/psychedelicLLM](https://github.com/l0d0v1c/psychedelicLLM) (activation noise on a small French persona model), [oelmiedany/perturbative-llm-cognition](https://github.com/oelmiedany/perturbative-llm-cognition) (article plus modified model). [P READMEs]
- **Added at fact-check.** "The Pain Axis: LLMs Represent Self-Directed Harm and Act to Relieve It" ([2609.16247](https://arxiv.org/html/2609.16247v2)) builds on self-steering: models pay a cost to remove an injected pain vector. "Language Models Act on Hidden Valence" ([2609.35591](https://arxiv.org/pdf/2609.35591v2)) appears closely related by title. Neither was opened [S].
- **Added at fact-check.** [freddie-freeloader/machinic-psychopharmacology](https://github.com/freddie-freeloader/machinic-psychopharmacology) (MIT): pharmacology-named steering operators (clamp, state-dependent gain), algebra only, no GPU harness [P].
- A 2024 study compared CLIP/FLAVA embedding spaces from simulated altered states with human questionnaires (Skipper and colleagues, [2410.00257](https://arxiv.org/abs/2410.00257v1); attribution from a search summary) [S].

#### 2.5 Organisations and people

| Group | What it does | Status / note |
|---|---|---|
| **Qualia Research Institute** (Andrés Gómez-Emilsson) | DMT "hyperbolic geometry" essay, Symmetry Theory of Valence (STV), tracer-replication psychophysics ([toolkit post](https://qri.org/blog/psychophysics-toolkit)) | Report-based; STV not consensus ([Wikipedia](https://en.wikipedia.org/wiki/Qualia_Research_Institute)). A Nov 2025 fundraiser forecast peer-reviewed papers in 2026; I found none. A [LessWrong post](https://www.lesswrong.com/posts/2xMyFFa9xcYnaEEuX/5-meo-dmt-sometimes-cancels-the-ebbinghaus-illusion) reports 5-MeO-DMT sometimes cancelling the Ebbinghaus illusion (informal). [S] |
| **Michael E. Johnson** | Originated STV (*Principia Qualia*, 2016); vasocomputation; "[A Paradigm for AI Consciousness](https://wrasse-purple-32ft.squarespace.com/2024-a-paradigm-for-ai-consciousness)" (2024, physicalist, substrate-sensitive) | No 2025-26 piece surfaced. [S] |
| **CIMC** (Joscha Bach) | [Whitepaper](https://cimc.ai/cimcWhitepaper.pdf) (v2, Apr 2026): consciousness as coherence-maximising second-order perception in self-organising substrates; Neural Cellular Automata and related architectures | Programmatic; hosts topic meetings where Lossfunk presented. [S] |
| **Eleos AI** (Robert Long, Rosie Campbell) | Long & Sebo et al., "[Studying AI Welfare Empirically](https://nonhumanminds.org/wp-content/uploads/2026/07/Studying-AI-Welfare-Empirically.pdf)" (Jul 2026); [introspection review](https://eleosai.substack.com/p/llm-introspection-where-are-we-now) | Principles: probabilistic, pluralistic, independent. [S] |
| **Sentience Institute** | AIMS public-attitude surveys; [2026 release](https://www.sentienceinstitute.org/press/aims-2026-press-release): support for respect (64%) and welfare standards (51%) fell vs 2021 | Attitudes, not evidence about minds. [S] |
| **Conscium** | Machine-consciousness work, agent verification, book *Perspectives on Machine Consciousness* ([blog](https://conscium.com/en/blog)) | [S] |
| **Araya** (Ryota Kanai) | Global-workspace line; AAAI 2026 measurement framework; temporal-continuity argument (JCS 2026) | Secondary sources only. [UNVERIFIED details] |
| **Nirvanic** (Suzanne Gildert) | Quantum agency hypothesis; pivoted to quantum RL for robots, stealth ([update](https://nirvanicai.substack.com/p/energised-by-harvard-nirvanic-goes)) | Speculative. [S] |
| **Levin lab** | Diverse intelligence; "Platonic space" of behaviour patterns, extended to AI ([Quanta, Nov 2026](https://www.quantamagazine.org/does-behavior-emerge-from-beyond-the-physical-world-20261130/)) | Strongly contested per the same article. [S] |
| **Laukkonen, Friston, Chandaria** | "[A beautiful loop](https://researchportal.scu.edu.au/esploro/outputs/journalArticle/A-beautiful-loop-An-active-inference/991013303524502368)", Neurosci. Biobehav. Rev. 176, 2025: world model, Bayesian binding, recursive "epistemic depth"; discusses psychedelics and AI | Theory with proposed, mostly untested predictions. [S] |
| **Active Inference Institute / VERSES** | Not substantively researched; no relevant 2026 result surfaced | Gap in this report |
| **"Symbolica-like" groups** | Not researched | Gap in this report |
| **Erik Hoel** | [2512.12802](https://arxiv.org/html/2512.12802): no non-trivial, falsifiable theory can judge current LLMs conscious; continual learning as the escape route | Contested premise (strength of the Kleiner-Hoel dilemma). [S] |

### 3. "Theory of consciousness" websites and databases

| Resource | What it is | What data it exposes |
|---|---|---|
| **Landscape of Consciousness**, [loc.closertotruth.com](https://loc.closertotruth.com/map) (R. L. Kuhn; map with À. Gómez-Marín) | Taxonomy from the 2024 paper (*Prog. Biophys. Mol. Biol.*; [PhilPapers](https://philpapers.org/archive/KUHALO.pdf)), about 225 theories in the paper, 450+ on the site, spectrum from materialism to idealism | Grid, category, list and map views. No download or licence confirmed. [S] |
| **Consciousness Atlas**, [consciousnessatlas.com](https://www.consciousnessatlas.com/) / [danilo-znamerovszkij/c-atlas](https://github.com/danilo-znamerovszkij/c-atlas) | Third-party sunburst of Kuhn's taxonomy; Kuhn not involved | **`src/config/taxonomy.json`** (11 top-level groups; I counted 457 leaf nodes) plus quiz and comparison JSON. No licence file. [P] |
| [earthgirl7/consciousness-landscape](https://github.com/earthgirl7/consciousness-landscape) | Another visualisation of Kuhn | MIT code [P] |
| [Mapa de la Consciencia](https://mapadelaconsciencia.es/en/) | 222 theories with influence/critique links, including contemplative and indigenous views | Web only, as far as found. [S] |
| **Lossfunk "Formalizing consciousness"** ([source](https://github.com/Lossfunk/formalizing-consciousness); Pages URL https://lossfunk.github.io/formalizing-consciousness/, linked from the page's own source [P]) | One programme's theory-building page, not a catalogue | Slides, framework, sweep links [P] |
| **ConTraSt**, [contrastdb.tau.ac.il](https://contrastdb.tau.ac.il/) (Yaron, Melloni, Pitts, Mudrik 2022, [Nat. Hum. Behav.](https://ideas.repec.org/a/nat/nathum/v6y2022i4d10.1038_s41562-021-01284-5.html)) | Database of experiments testing GNWT, HOT, IIT, RPT | 412 experiments in the paper, 518 shown on the site; interactive querying. Export not confirmed. Finding: design choices predict which theory a study supports. [S] |
| **Cogitate** ([data bundles](https://www.arc-cogitate.com/data-bundles), [repo](https://github.com/Cogitate-consortium/cogitate-data)) | Adversarial test of IIT vs GNWT, [Nature 2025](https://pubmed.ncbi.nlm.nih.gov/40307561/), n=256, fMRI/MEG/iEEG | Raw and BIDS data; preregistration osf.io/92tbg. Both theories substantially challenged. [S] |
| **Lossfunk sweep export** | Awareness-vs-use studies with reasons | In [`results/`](https://github.com/Lossfunk/consciousness-sweep/tree/main/results); unvetted [P] |
| consciousnesslibrary.org, theconsciousness.ai | Aggregator sites seen in search | Secondary; do not cite as primary |

**Identification.** I could not confirm any site literally titled "Theory of Consciousness" (e.g. a theoriesofconsciousness.com). If the user means a big browsable map of theories, it is almost certainly Kuhn's Landscape or the Atlas. If the mention came in the same breath as Lossfunk, it is probably the Lossfunk project page. Ask the user before building on either.

## Established vs contested vs speculative

**Reasonably established**
- Activation steering and ablation change LLM behaviour and self-description in causal, repeatable ways.
- Some post-trained models detect injected concept vectors with near-zero false positives at baseline (multiple groups).
- Self-reports about experience depend heavily on prompting, post-training and steering.
- In humans, no major theory has won; Cogitate challenged both IIT and GNWT.

**Contested**
- Whether detection of injections is "introspection" or generic anomaly detection plus confabulation.
- Whether J-space is a global workspace in the theory's sense (no recurrence; authors' own caveat; no independent peer-reviewed replication found; invited commentary exists, e.g. Dehaene and Naccache).
- Whether Berg et al.'s deception-feature result reflects honesty, role-play suppression or prompt demand.
- Whether bliss-style attractors generalise beyond particular training recipes and large sizes.
- Hoel's disproof; substrate-dependent views (Johnson, IIT) vs functionalism (Thorat-Chopra, Chopra).

**Speculative or hype-prone**
- STV, Levin's Platonic space, quantum agency (Nirvanic): little or no decisive test.
- Press framing of "AI says it is conscious when lying is off".
- "LLMs reproduce psychedelic experiences": prompting on a corpus saturated with trip reports reproduces trip-report style.
- Self-published "attractor" consciousness literature.

**Failed or negative results worth keeping**: Kaiser & Enderby (no hidden sentience belief); no bliss capture in ≤7B models; Lossfunk eval-awareness pilot failed its own manipulation checks (high zero-cue recognition baseline 0.915) [P].

## Quantitative anchors

| Measure | Value | Source and tag |
|---|---|---|
| Concept-injection success, Opus 4.1 | ~20% | Lindsey [S] |
| False positives, open-weight detection | 0% across tested prompts at baseline; 7.3% after refusal ablation | Macar README [P] |
| Detection boost: refusal ablation / trained vector | 10.8% → 63.8% (+53 points) / "+75%" | Macar README [P] |
| Detection circuit depth | ~70% | Macar README [P] |
| Latent detection with informative prompt | 0.3% → 39.2%, FP +0.6% | Pearson-Vogel [S] |
| J-space capacity | tens of concepts | Anthropic [S] |
| Self-steering in frustration scenarios (Qwen3-8B) | up to 68% of rollouts (framing-specific; not reproduced from logs) | Machinic Psychopharmacology [S] |
| Negative-valence vector choice, real vs placebo | ~3x | same [S] |
| MEQ-30, neutral vs psychedelic prompt | 0.046 → 0.748 | Can LLMs Get High (repo data README quotes the same manuscript means) [P] |
| Sentience-denial study range | 0.6B-70B, ~50 questions | Kaiser & Enderby [S] |
| Spiritual bliss under harmful roles | ~13% by 50 turns | secondary on system card [S] |
| Theories catalogued | ~225 (paper), 450+ (site) | Kuhn [S] |
| ConTraSt experiments | 412 (paper), 518 (site) | [S] |
| Lossfunk sweep | 7,450 indexed / 1,372 read / 215 prospects | [P] |

## Implications for the psychedelic-LLM programme

### Premise corrections
1. **"LLMs are neural networks too" does not transfer the mechanism.** Psychedelics act mainly through 5-HT2A receptors in a recurrent, continuously active system with neuromodulation and plasticity. An LLM has none of these. Any analogue must be defined at the computational level (gain, precision of priors, entropy, cross-layer broadcast) and labelled as a modelling choice.
2. **Durability needs a weight change or persistent context.** Steering ends when the hook is removed. Separate *acute* (activation) from *lasting* (finetuning, weight edit, memory) conditions.
3. **Self-report is not the primary readout.** Post-training shapes it directly. Pair every report with behavioural and internal measures.
4. **The idea is not untouched.** Controlled (placebo, dose) mechanistic work on "drugs for LLMs" already exists (Black & Bloom, §2.4), so do not claim "first controlled". The most that might be claimable is "first pre-registered test framed against psychedelic neuroscience and theories of consciousness", and only after a fresh search (including the leads marked unverified) and a check of the sibling domain reports.
5. **It will not show whether LLMs are conscious.** At best it shows which functional signatures that theories tie to awareness exist and how they break.

### Mappings

| Human phenomenon | LLM analogue to measure | Perturbation | Where it breaks |
|---|---|---|---|
| Relaxed priors (REBUS-type) | Weight of prior/instruction vs evidence; entropy; authority/sycophancy deference | Temperature is a weak control; scale mid/late-layer activations; dampen "assistant" or deference directions | Output entropy is not brain signal entropy |
| Ego dissolution | Self/other attribution errors; prefill-ownership detection; pronoun and persona stability; Assistant Axis projection | Ablate or steer away from assistant/self directions | The "self" may be a trained persona only |
| Changed access / "more gets in" | J-lens workspace size, content turnover, what becomes reportable | Gain or noise on J-space vs non-J-space | No recurrence or ignition dynamics |
| Altered perception | Illusion-susceptibility in multimodal or diffusion models (Lossfunk probe code) | Precision manipulation at visual-encoder layers | Model illusions can come from dataset statistics |
| Insight / noesis | Confidence vs accuracy (metacognitive calibration) | Same vectors | Verbalised certainty is cheap |
| After-effects | Behaviour after finetuning on perturbed generations | LoRA | This is training, not plasticity in the pharmacological sense |

### Experiment seeds
1. **Awareness-vs-use under perturbation (best bridge to Lossfunk).** Operationalise "X-available-to-report" as J-space presence and "X-encoded-but-not-reportable" as linear decodability outside it, matched for decoder accuracy. Measure distractor control and confidence calibration in both. Then apply a perturbation "drug" and ask which function degrades or appears. Pre-register; the first-order-signal confound is the main threat.
2. **Dose-response introspection.** Sweep perturbation type and strength; measure detection, identification, false positives and capability loss. Content-agnostic anomaly detection predicts detection without identification. Include incoherence-matched controls.
3. **Base vs DPO vs abliterated.** Run the same "dose" across checkpoints (OLMo releases intermediate ones). If altered-state reports appear only after preference training, the report is a persona product.
4. **Two-question coding.** Score outputs separately for "how is the world/self arranged" and "how is it given", following Thorat's slides; blind raters; compare with the human clinical-atlas contrasts.
5. **Placebo and expectancy arm.** Cross real/sham steering with "you were given a psychedelic"/neutral framing, as in human trials. Black & Bloom already cross real/placebo arms with framing variants; the specific expectancy contrast is the possible addition.
6. **Corpus-mimicry control.** Compare perturbation effects in a model whose training data includes trip reports with a filtered or pre-report model, or at least test that effects are not reducible to prompting.
7. **Self-titration.** Black & Bloom already offered vectors as tools across framings with zero-vector placebos, so treat this as a replication. The possible addition is norm-matched random-direction controls (check their repo first).
8. **Acute vs lasting.** After a perturbed session, test carry-over with context cleared (expected: none) and after finetuning on the session (expected: some).

## Repos, datasets and tools

All GitHub URLs below passed `git ls-remote` on 2026-12-25 (all 37 Lossfunk repos too).

| URL | One line | Licence |
|---|---|---|
| https://github.com/Lossfunk/formalizing-consciousness | Framework page and slides | none found |
| https://github.com/Lossfunk/consciousness-sweep | Literature sweep and results export | none found |
| https://github.com/Lossfunk/Denoising-models-illusion-representations | Probe/ablate/inject code and effect-size tables | none found |
| https://github.com/Lossfunk/authority-bias | Direction removal and attribution patching for deference | MIT |
| https://github.com/paraschopra/invertedpassion-notes | Chopra's archived notes incl. consciousness | not checked |
| https://github.com/anthropics/jacobian-lens | J-lens reference implementation (unmaintained) | Apache-2.0 |
| https://github.com/Festyve/jspace-viz | Live J-space visualiser for open models | Apache-2.0 |
| https://github.com/safety-research/introspection-mechanisms | Macar et al. code | none found |
| https://github.com/uzaymacar/introspective-awareness | Open-model replication of injected thoughts (HF dataset linked) | MIT |
| https://github.com/acsresearch/latent-introspection-code | Latent Introspection code | MIT |
| https://github.com/bamdadd/introspection-scaling | Scaling ladder replication (unreviewed) | MIT |
| https://github.com/riverjim-web/I-Spy-At-Home | Pre-registered prefill test on Llama 3.1 8B (unreviewed) | MIT |
| https://github.com/mepotts/llm-introspection | Confound-controlled study, Gemma 2 2B (unreviewed) | MIT |
| https://github.com/safety-research/assistant-axis | Persona direction, drift, capping | none found |
| https://github.com/recursivelabsai/Mapping-Spiritual-Bliss-Attractor | Attractor write-up; treat claims cautiously | MIT |
| https://github.com/opitaru-sys/bliss-attractor-study | Transcripts and harness, 2-10 model rooms | none found |
| https://github.com/teddy4445/can_llm_get_high | Prompted-psychedelic replication notebook (needs an Erowid export) | MIT |
| https://github.com/UKGovernmentBEIS/llm-self-steering | Black & Bloom: 40 steering "drugs", placebo arms, dose calibration, logs | none found |
| https://github.com/freddie-freeloader/machinic-psychopharmacology | Pharmacology-style steering operators (algebra only) | MIT |
| https://github.com/cneckar/neuromod-llm-poc | Neuromodulation packs, placebo design | MIT |
| https://github.com/Rodrigo-Motta/trippin-transformers | Entropic-brain style tests | none found |
| https://github.com/l0d0v1c/psychedelicLLM | Activation perturbation explorer | none found |
| https://github.com/oelmiedany/perturbative-llm-cognition | Modified-transformer chat | not checked |
| https://github.com/nulone/sae-consciousness-steering-pitfalls | SAE steering failure modes | MIT |
| https://github.com/danilo-znamerovszkij/c-atlas | Kuhn taxonomy JSON and visualisation | none found |
| https://github.com/earthgirl7/consciousness-landscape | Kuhn visualisation | MIT |
| https://github.com/Cogitate-consortium/cogitate-data | Cogitate data documentation | none found |

Non-GitHub data: [ConTraSt](https://contrastdb.tau.ac.il/), [Cogitate bundles](https://www.arc-cogitate.com/data-bundles), [Machinic Psychopharmacology eval logs](https://ukgovernmentbeis.github.io/llm-self-steering/transcripts/), [CulturalBench](https://huggingface.co/datasets/Lossfunk/Multilingual_CulturalBench) (not relevant here). Repos with "none found" licences should not have code or data copied without permission.

## Open questions and gaps (as of Dec 2026)

"Not found" means my searches did not surface it, not that it does not exist.

1. No study found that applies **pre-registered** perturbations framed against psychedelic neuroscience with internal, behavioural and report measures together. Placebo control, dose sweeps, behaviour and report measures already exist without that framing (Black & Bloom).
2. No study found measuring what **global** perturbations do to J-space capacity or turnover. Targeted J-space ablations, swaps and injections, and whether models report them, have been studied (Anthropic; LessWrong post in §2.3). Unverified lead: 2612.38943.
3. No awareness-vs-use dissociation battery (the Thorat-Chopra test) on LLMs was found. **Low confidence:** this was barely searched. The J-space paper already contrasts reportable J-space with non-J-space processing, which is a near neighbour.
4. Lossfunk's explanatory profile has no LLM counterpart, and its atlas does not cover psychedelic states (as far as the slides show).
5. Introspection work found here concerns injected vectors (including drug-named vectors and Gaussian-noise controls), not global perturbations such as activation gain or ablation of self directions as the object to be identified. Not exhaustively searched.
6. Lasting change: no study found comparing acute steering with finetuning-consolidated "after-effects" on self-model measures.
7. No explicit psychedelic-expectancy-by-drug factorial for LLM self-reports found. Partial prior art: Black & Bloom cross real/placebo steering with framing and primer variants.
8. QRI's geometric and symmetry predictions have not been tested on artificial networks, as far as found.
9. No adversarial collaboration between theories using model organisms.
10. ConTraSt and Kuhn's taxonomy are not linked to LLM-testable predictions.

## Sources

**Primary material read directly (GitHub)**
- https://github.com/Lossfunk (37 repos), especially formalizing-consciousness (page and two slide decks), consciousness-sweep (README, docs/lessons.md, results), auto-preprints, verbalizing-eval-awareness, lo4-discovery
- https://github.com/paraschopra/invertedpassion-notes
- READMEs of anthropics/jacobian-lens, safety-research/introspection-mechanisms, safety-research/assistant-axis, uzaymacar/introspective-awareness, and the drug-analogue repos listed above; c-atlas taxonomy.json

**Seen through search only**
- https://arxiv.org/abs/2609.33366 · https://arxiv.org/html/2512.12802 · https://arxiv.org/html/2601.01828 · https://arxiv.org/html/2603.21396v4 · https://arxiv.org/html/2602.20031v2 · https://arxiv.org/abs/2603.05414 · https://arxiv.org/html/2503.07513v2 · https://arxiv.org/html/2605.26242v1 · https://arxiv.org/pdf/2410.13787 · https://arxiv.org/html/2510.24797v2 · https://arxiv.org/html/2601.15334v1 · https://arxiv.org/html/2607.28607v1 · https://arxiv.org/pdf/2607.15495 · https://arxiv.org/pdf/2611.22670 · https://arxiv.org/pdf/2612.09633 · https://arxiv.org/pdf/2606.30571 · https://arxiv.org/abs/2410.00257v1
- https://ojs.aaai.org/index.php/AAAI-SS/article/download/42549/50109/46650 · https://proceedings.mlr.press/v306/chopra26a.html · https://letters.lossfunk.com/p/first-steps-towards-full-stack-functionalist · https://letters.lossfunk.com/p/can-ai-models-be-conscious · https://letters.lossfunk.com/p/how-to-make-progress-on-metaphysical · https://www.linkedin.com/in/akbar/
- https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3 · https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1
- https://qri.org/blog/psychophysics-toolkit · https://en.wikipedia.org/wiki/Qualia_Research_Institute · https://cimc.ai/cimcWhitepaper.pdf · https://nonhumanminds.org/studying-ai-welfare-empirically/ · https://www.sentienceinstitute.org/press/aims-2026-press-release · https://conscium.com/en/blog · https://www.quantamagazine.org/does-behavior-emerge-from-beyond-the-physical-world-20261130/ · https://rubenlaukkonen.substack.com/p/a-beautiful-loop
- https://loc.closertotruth.com/map · https://philpapers.org/archive/KUHALO.pdf · https://www.consciousnessatlas.com/ · https://mapadelaconsciencia.es/en/ · https://contrastdb.tau.ac.il/ · https://pubmed.ncbi.nlm.nih.gov/40307561/
- Other links are given inline.

## Verification log (independent fact-check)

Checked 2026-12-25. **Limits:** the shared web-search budget ran out repeatedly, so only a few searches ran, and arxiv.org and lesswrong.com could not be fetched. GitHub was fully usable. "Could not verify" means not checked against a source, not that the claim is wrong. The [S] items listed as such below still need checking before quoting.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Thorat & Chopra framework, arXiv 2609.33366, q-bio.NC, first posted 27 Sep, revised | Confirmed (search listing; project page links v3) | https://arxiv.org/abs/2609.33366 · https://github.com/Lossfunk/formalizing-consciousness |
| 2 | Core test, initial functional results, "planned" model, AST | Confirmed | project page and CIMC slides, same repo |
| 3 | 0.52 vs 0.30 slide figure; Tsushima 2006; welfare / constitution / J-space motivation | Confirmed | `assets/cimc-topics-meeting-2026-12-07.pdf` in that repo |
| 4 | 2 Dec slides: 86 targets, 11 comparisons, two questions, microphenomenology, no psychedelics | Confirmed | `assets/building-the-explanatory-profile.pdf` |
| 5 | Talks table and blog date | Confirmed against the project page | same repo |
| 6 | Sweep counts 7,450 / 1,372 / 215 / 13 / 61; 206 of 255 of 394 | Confirmed | https://github.com/Lossfunk/consciousness-sweep (results README, docs/lessons.md) |
| 7 | auto-preprints lists 34 findings | Confirmed (34 table rows; 29 folders) | https://github.com/Lossfunk/auto-preprints |
| 8 | Authority Bias: NeurIPS 2026 poster, Kumar & Chopra, 2609.37616 | Confirmed (authors' own README) | https://github.com/Lossfunk/authority-bias |
| 9 | Lossfunk has exactly 37 public repos | Could not verify the total; all 37 listed exist | git ls-remote |
| 10 | Macar: 0% FP, absent in base models, DPO not SFT, ~70% depth | Confirmed; 0% is baseline only | https://github.com/safety-research/introspection-mechanisms |
| 11 | Macar boosts "~53% / ~75%" | Corrected: 10.8% → 63.8% (points), FP 0 → 7.3%; "+75%" | same |
| 12 | Latent Introspection 0.3% → 39.2%, FP +0.6% | Could not verify the numbers; code, arXiv ID, noise control and default model confirmed | https://github.com/acsresearch/latent-introspection-code |
| 13 | Machinic Psychopharmacology authors [UNVERIFIED] | Corrected: Sid Black and Joseph Bloom | search result for the LessWrong post; https://github.com/freddie-freeloader/machinic-psychopharmacology |
| 14 | Its 40 vectors, ego_death and dissociated, Qwen3-8B/32B, placebo | Confirmed; official code repo was missing and is now added | https://github.com/UKGovernmentBEIS/llm-self-steering |
| 15 | Its 68%, 14.3 vs 8.2 points, ~3x negative valence | Could not verify; rough log count shows strong framing dependence | released logs in that repo |
| 16 | Can LLMs Get High: 3,000 narratives, 1,085 reports, 0.156→0.548, 0.046→0.748 | Confirmed against authors' repo | https://github.com/teddy4445/can_llm_get_high |
| 17 | Assistant Axis repo test on Qwen 3 32B found no clear advantage | Confirmed | https://github.com/samschueth/assistant-axis-validity |
| 18 | jacobian-lens Apache-2.0, unmaintained | Confirmed | https://github.com/anthropics/jacobian-lens |
| 19 | J-space paper claims (2607.15495) | Partly confirmed (title, J-space, middle layers); capacity and ablation details only from summaries | https://transformer-circuits.pub/2026/workspace/ |
| 20 | c-atlas: 11 groups, 457 leaf nodes, no licence file | Confirmed | https://github.com/danilo-znamerovszkij/c-atlas |
| 21 | Lossfunk Pages URL [UNVERIFIED] | Corrected: confirmed from page source | https://github.com/Lossfunk/formalizing-consciousness |
| 22 | Gap claims 1, 2, 5, 7 and premise "first controlled version" | Corrected / softened: counter-examples or near neighbours exist | rows 12, 14; §2.3 |
| 23 | Gap claim 3 (no awareness-vs-use battery on LLMs) | Could not verify; barely searched | §2.3 lead 2612.38943 |
| 24 | Gap claims 4, 6, 8, 9, 10 | Gap 4 (slides part) confirmed; 6, 8, 9, 10 could not verify | slides |
| 25 | Lindsey ~20%; Berg 96% vs 16%; Kaiser & Enderby; bliss 13% / 4 of 7; Kuhn counts; ConTraSt counts; Cogitate n=256; Chopra's AAAI and ICML papers; Akbar Pasha talk; CIMC, Sentience Institute, Levin items | Could not verify (not re-searched). The [UNVERIFIED] tags on these stand | none |

**GitHub links:** every GitHub repository URL in the report, including the 37 Lossfunk repos, passed `git ls-remote`. None was removed. The three added repos were cloned successfully.

**Added:** Black & Bloom code and logs; The Pain Axis and Hidden Valence; a pharmacology-operator repo; J-space commentary, verbalisation post and the unverified 2612.38943 lead.

**Next checks when search and arXiv access are available:** 2612.38943; 2609.16247 and 2609.35591; a dedicated search for gap 3 and gap 6; the Black & Bloom post's own numbers.
