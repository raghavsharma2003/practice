# Feasibility: open models, public brain/psychedelic datasets, compute and hosting

Research date: 2026-12-25.

**Evidence tags.** **[V]** = I checked it directly (GitHub file or `git ls-remote`, OpenNeuro S3 listing, or a measurement on this machine). **[S]** = from a web-search summary of a page I did not read in full. **[B]** = background knowledge from before this session, not re-checked. **[UNVERIFIED]** = could not confirm.

**Limits of this pass.** openneuro.org, erowid.org and arXiv could not be fetched (network policy), and the shared web-search budget ran out before I could check free-GPU quotas, questionnaire licences, Goodfire's current status, Gemma 4's licence and Qwen-Scope's licence.

## TL;DR

- **Use Gemma 3 (270M to 27B) as the main platform.** It has the densest public tooling: SAEs, transcoders and MLP SAEs for both base and chat variants in SAELens, circuit-tracer transcoders, Neuronpedia support, and natural-language autoencoders (NLAs) at 12B and 27B.
- **Use Qwen as the replication family.** Qwen3 has per-layer transcoders (0.6B to 14B); Qwen3 and Qwen3.5 have Qwen-Scope residual SAEs. The newest models (Qwen3.8, Qwen4) have little or no public feature tooling I could find.
- **CPU-only (4 cores, 15 GB) is enough for pipeline development, not for introspection science.** Measured: about 21 tok/s for a GPT-2-sized model and 3 tok/s for a Gemma-3-1B-shaped model, under heavy load from other processes.
- **The best human reference data is PsiConnect (OpenNeuro ds006110).** It is CC0, has 65 subject folders, and holds item-level 5D-ASC (94 items), MEQ30 and EDI responses with item text for 62 participants. It is open-label with a baseline session and **no placebo condition**.
- **OpenNeuro is scriptable over S3** (`s3.amazonaws.com/openneuro.org`). My scan of 2,602 dataset prefixes found LSD, psilocybin, DMT+harmine and ketamine data, but no ayahuasca, 5-MeO-DMT or DMT EEG-fMRI dataset (re-scan found the same).
- **Erowid is effectively off-limits without written permission.** Its terms reportedly forbid feeding reports into AI systems.
- **Introspection in small open models is weak to absent.** Several replications find near-zero spontaneous detection of injected concepts up to 7B to 32B. Larger or specific models do better: Gemma-3-27B-IT detects at modest rates with 0% false positives, an ability traced to post-training (especially DPO) ([Macar et al. 2026](https://arxiv.org/abs/2603.21396)), Qwen2.5-Coder-32B detects earlier-turn injections ([Pearson-Vogel et al. 2026](https://arxiv.org/abs/2602.20031)), and open-weight models can recognise dropout or Gaussian noise applied to their activations ([Fornasiere et al. 2026](https://arxiv.org/abs/2604.17465)).
- **The idea is not untouched.** There is a "Can LLMs Get High?" preprint (prompting plus MEQ30), a 2024 study that simulated altered states by manipulating attention in CLIP/FLAVA and compared the result with altered-states questionnaires ([Skipper et al.](https://arxiv.org/abs/2410.00257)), self-steering with a menu of steering vectors ([Black & Bloom 2026](https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3)) and small noise-injection hobby repos. None I found combines feature-level perturbation of an LLM, matched controls and human item-level comparison.
- **Budget:** about $135 to $2,600 of GPU for three months, depending mostly on whether an interactive server runs around the clock; training new SAEs or heavy 27B to 70B work is $1,500 to $5,000.
- **Host** a self-hosted Neuronpedia inference server or a thin FastAPI + forward-hook server. Use EasySteer or vLLM-Hook if you need throughput. Ollama is unsuitable.

## Findings

### 1. Open-weight models

#### 1.1 Landscape

- **Qwen.** The official READMEs list Qwen3.5 at 0.8B, 2B, 4B, 9B, 27B, 35B-A3B, 122B-A10B and 397B-A17B (Feb to Mar 2026), then Qwen3.6-27B and 35B-A3B (Apr 2026), and Qwen3.8-27B and 2.4T-A95B (Aug 2026) ([Qwen team, 2026, GitHub](https://github.com/QwenLM/Qwen3.6)) [V]. Qwen4-35B-A3B appeared on 2026-12-04, built on a hybrid of linear and sparse attention with n-gram embeddings ([Qwen team, 2026, GitHub](https://github.com/QwenLM/Qwen4)) [V]. It is reported as Apache 2.0 [S]. The Qwen3.5 repo's LICENSE is Apache 2.0 [V]; check each model card for the weights.
- **Gemma.** Google's library README documents Gemma 4, including E4B ([google-deepmind/gemma](https://github.com/google-deepmind/gemma)) [V]. Gemma 3 weights are under the Gemma Terms of Use [B]. Gemma 4 (April 2026: E2B, E4B, 26B MoE, 31B; a 12B added June 2026) is **Apache 2.0** ([Google Open Source Blog](https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html)) [S].
- **gpt-oss.** `gpt-oss-20b` (runs in 16 GB) and `gpt-oss-120b` (117B total, 5.1B active) are Apache 2.0 and require the harmony chat format ([OpenAI, 2025, GitHub](https://github.com/openai/gpt-oss)) [V].
- **Llama.** The official table ends at Llama 4 (April 2025). All releases use custom community licences ([Meta, GitHub](https://github.com/meta-llama/llama-models)) [V].
- **Other large releases.** DeepSeek-V4.1-Flash (MIT, 552B total) came out on 2026-09-10, with a post-training revision ("1214") on 2026-12-14 ([SiliconANGLE](https://siliconangle.com/deepseek-releases-v4-1-flash-says-it-outperforms-flagship-v4-pro), [VentureBeat](https://venturebeat.com/technology/deepseek-v4-1-flash-1214-arrives-as-open-weights-under-mit-license-with-autonomous-desktop-control)). Mistral 5 Nano and Flash previews (95B and 422B total, about 7B and 24B active) followed on 2026-12-17 under a modified-MIT licence with a revenue gate ([InfoWorld](https://www.infoworld.com/article/4263203/mistral-5-open-weight-models-put-a-1b-revenue-gate-on-enterprise-use.html)) [S]. All are too large for cheap mechanistic work.

#### 1.2 Interpretability coverage

SAELens's registry holds 171 releases ([decoderesearch/SAELens `pretrained_saes.yaml`](https://github.com/decoderesearch/SAELens)) [V]. circuit-tracer lists these transcoder sets ([Hanna & Piotrowski, README](https://github.com/decoderesearch/circuit-tracer)) [V].

| Model | SAEs | Transcoders for attribution graphs | Other | Verdict |
|---|---|---|---|---|
| Gemma 3 270M, 1B, 4B, 12B, 27B (PT and IT) | Gemma Scope 2: residual, MLP | Yes (needs the `nnsight` backend) | Neuronpedia; Jacobian-lens examples at 4B; NLAs at 12B-IT and 27B-IT | **Primary** |
| Gemma 4 E2B to 31B | Matryoshka SAEs from Decode Research (June 2026; [`decoderesearch/gemma-4-saes`](https://huggingface.co/decoderesearch)) [S]; none in the SAELens registry file checked | None listed by circuit-tracer | Apache 2.0; Neuronpedia model pages; E2B NLA v0 ids appear in Neuronpedia code [V] | **Young tooling; check before ruling out** |
| Gemma 2 2B / 9B | Gemma Scope 1 | 2B: per-layer (PLT) and cross-layer (CLT) | Longest-running graph and steering support on Neuronpedia | Good for method validation |
| Qwen3 0.6B to 14B | Qwen-Scope (1.7B, 8B, 30B-A3B bases) | PLTs at 0.6, 1.7, 4, 8, 14B | 1.7B also has OpenMOSS CRM (attention replacement) | **Replication family** |
| Qwen3.5 2B, 9B, 27B, 35B-A3B | Qwen-Scope residual | None listed | Mostly base-model SAEs; 27B is instruct | Modern, SAE-only |
| Qwen 3.6 / 3.8 / 4 | None in SAELens; unofficial community SAEs for 3.6-27B ([example](https://huggingface.co/caiovicentino1/qwen36-27b-sae-multilayer)) [S] | None listed | Community Jacobian-lens ports for 3.6-27B | Avoid for features |
| Llama 3.1 8B | Llama Scope; Instruct SAEs (Goodfire, andyrdt) | Instruct PLTs (`facebook/crv-8b-instruct-transcoders`) | NDIF | Solid, older |
| Llama 3.2 1B | | PLT and CLT | | Small demo model |
| Llama 3.3 70B | Goodfire | | NLA; Assistant Axis demo; NDIF | Best large instruct option |
| gpt-oss-20b | andyrdt | CLT | Reasoning model; Neuronpedia | Reasoning-model arm |
| GPT-2, Pythia | Many | GPT-2 via TransformerLens | Pythia has training checkpoints | Toy and control only |

Sources for the table: [Gemma Scope 2 announcement (Google DeepMind, 2025-12-19)](https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior) [S]; [Qwen-Scope, 2026, arXiv 2605.11887](https://arxiv.org/abs/2605.11887) [S]; [natural_language_autoencoders](https://github.com/kitft/natural_language_autoencoders) [V]; [Neuronpedia](https://github.com/hijohnnylin/neuronpedia) [V].

Two tools from 2026 matter for this programme:

- **Jacobian lens.** Anthropic's reference code reads what an internal activation is disposed to make the model say, by transporting it through an averaged Jacobian. It accompanies "Verbalizable Representations Form a Global Workspace in Language Models" ([Anthropic, 2026, Transformer Circuits](https://transformer-circuits.pub/2026/workspace/index.html); [code](https://github.com/anthropics/jacobian-lens), Apache 2.0) [V for code; paper not read]. The paper is also [arXiv 2607.15495](https://arxiv.org/abs/2607.15495) (July 2026). A global-workspace readout under perturbation is a natural measurement.
- **Natural-language autoencoders (NLAs).** These are paired models mapping activations to text and back. Released checkpoints cover Qwen2.5-7B-Instruct, Gemma-3-12B-IT, Gemma-3-27B-IT and Llama-3.3-70B-Instruct, each at about two-thirds depth ([Anthropic, 2026](https://transformer-circuits.pub/2026/nla/index.html); [library](https://github.com/kitft/natural_language_autoencoders)) [V]. They give a second, report-independent description of a perturbed state.

**Recommendation.** Develop on Gemma-3-270M-IT and 1B-IT. Run the main experiments on Gemma-3-12B-IT, where SAEs, transcoders and an NLA all exist. Scale checks to 27B-IT and replicate on Qwen3-8B. Add Llama-3.3-70B through NDIF for the introspection arm.

### 2. Human psychedelic neuro data

#### 2.1 OpenNeuro (sizes summed from S3 listings, 2026-12-25) [V]

| Accession | Content | Subject folders | Size | Licence |
|---|---|---|---|---|
| [ds003059](https://openneuro.org/datasets/ds003059) | LSD 75 µg IV against placebo, resting and music fMRI (Imperial; Carhart-Harris et al. 2016, PNAS) | 15 | 15.4 GB | CC0 |
| [ds006072](https://openneuro.org/datasets/ds006072) | Psilocybin precision functional mapping with methylphenidate control (WashU; [Siegel et al. 2024, Nature](https://www.nature.com/articles/s41586-024-07624-5) [B]; [data descriptor, 2025, Sci Data](https://www.nature.com/articles/s41597-025-05189-0) [S]) | 11 (7 people plus 4 replications) | 3.4 TB | CC0 |
| [ds006110](https://openneuro.org/datasets/ds006110) | PsiConnect: psilocybin 19 mg; fMRI, diffusion, EEG; rest, meditation, music, film ([2026, Sci Data](https://www.nature.com/articles/s41597-026-07312-1) [S]) | 65 (descriptor reports 62) | 719 GB (469 GB derivatives) | CC0 |
| [ds006644](https://openneuro.org/datasets/ds006644) | DMT + harmine during meditation retreat, fMRI | 40 | 134 GB | CC0 |
| [ds007768](https://openneuro.org/datasets/ds007768) | DMT + harmine FDG-PET | 14 | 63 GB | CC0 |
| [ds005917](https://openneuro.org/datasets/ds005917) | NIMH ketamine mechanism-of-action study | 58 | 76 GB | CC0 |
| [ds001725](https://openneuro.org/datasets/ds001725), [ds002154](https://openneuro.org/datasets/ds002154) | Mouse psilocybin resting fMRI | 40 / 24 | 5.4 / 2.9 GB | CC0 |

- S3 access works without credentials: `https://s3.amazonaws.com/openneuro.org?list-type=2&prefix=ds006110/`. GitHub mirrors under `OpenNeuroDatasets/` answer `git ls-remote` but hold pointers, not imaging data.
- **PsiConnect has no placebo.** It is open-label: a baseline session, then a 19 mg session; meditation training was assigned to half the cohort without randomisation ([ANZCTR](https://anzctr.org.au/ACTRN12621001375842.aspx)) [S]. Its main results are reported in [Stoliker et al. 2026, Nature, "Psychedelics align brain activity with context"](https://doi.org/10.1038/s41586-026-10910-z) (cited in the dataset README [V]; paper not read). Read this before designing a brain-model comparison.
- **Motion confound in ds003059.** Its README reports mean framewise displacement of 0.12 under LSD against 0.074 under placebo (p = 0.0002) in the 15 analysed subjects, after excluding 4 others for motion [V]. Any entropy or connectivity "target" derived from it inherits this.

#### 2.2 EEG outside OpenNeuro

- [NEMAR nm001091](https://github.com/nemarDatasets/nm001091): inhaled DMT 20/40 mg, 19 adults, EEG, ECG, respiration and skin conductance with phenomenology, CC BY 4.0 (D'Amelio et al. 2026; [Zenodo 23111171](https://doi.org/10.5281/zenodo.23111171)) [V].
- [NEMAR nm001094](https://github.com/nemarDatasets/nm001094): inhaled DMT in natural settings, 35 participants, 24-channel EEG plus scales, CC BY 4.0 (Pallavicini, Tagliazucchi et al.; [Zenodo 3992359](https://zenodo.org/records/3992359)) [V].
- [Zenodo 18850897](https://zenodo.org/records/18850897): DMT + harmine EEG microstates, about 450 MB preprocessed [S].
- [NEMAR nm000400](https://github.com/nemarDatasets/nm000400): human intracranial EEG under 0.5 mg/kg ketamine, CC BY 4.0 (Kauvar et al. 2025, via DANDI 001347) [V].
- **Not found openly:** the Imperial DMT EEG-fMRI data ([Timmermann et al. 2023, PNAS](https://www.pnas.org/doi/10.1073/pnas.2218949120)), 5-MeO-DMT EEG, ayahuasca EEG, and an LSD/psilocybin/ketamine MEG repository (the data are reused in papers, but I could not identify the accession). Request access from the authors. Imperial's dataset repository is now "Helix" [S].
- The "Psychedelic Data Society" named in the brief did not surface and is [UNVERIFIED].

#### 2.3 Receptor maps

- [Hansen et al. 2022, Nature Neuroscience](https://doi.org/10.1038/s41593-022-01186-3): 19 receptors and transporters across 9 systems from over 1,200 healthy people [S]. Data: [netneurolab/hansen_receptors](https://github.com/netneurolab/hansen_receptors), **CC BY-NC-SA 4.0** (`LICENSE.md`) [V], so non-commercial and share-alike. Toolbox: [neuromaps](https://github.com/netneurolab/neuromaps), **CC BY-NC-SA 4.0** [V].
- [Beliveau et al. 2017, J Neurosci](https://pmc.ncbi.nlm.nih.gov/articles/PMC5214625): high-resolution serotonin atlas including 5-HT2A ([11C]Cimbi-36), 210 people across targets; files at [Zenodo 3975561](https://zenodo.org/record/3975561) [S]. The atlas page reportedly requires attribution and share-alike ([NRU](https://xtra.nru.dk/FS5ht-atlas)); the exact licence version and any non-commercial clause are [UNVERIFIED].

### 3. Text data and questionnaires

#### 3.1 Trip reports

- **Erowid.** The vault pages reportedly forbid downloading, analysing or feeding report data into any AI system without written permission from Erowid Center, and require permission before publishing aggregate analyses ([About the Experience Vaults](https://www.erowid.org/experiences/exp_about.cgi)) [S]. Ask them in writing before any use. Do not use scraped copies.
- **Reddit.** The terms reportedly prohibit model training on Reddit data without permission and require a separate agreement for research beyond standard limits; all from third-party summaries ([example](https://www.cpomagazine.com/digital/reddits-2026-api-changes-what-enterprise-data-and-privacy-teams-need-to-know/)) [S, low]. Treat as closed unless Reddit for Researchers approves.
- **PsychonautWiki.** Commonly described as CC BY-SA 4.0 [B, UNVERIFIED this session]. It has effect descriptions, useful as a feature-labelling taxonomy.
- **Better source:** the open-ended and item-level responses that shipped with the CC0 datasets. Some free text in PsiConnect is withheld as "nd" for sensitivity [V].

#### 3.2 Questionnaires with human data

PsiConnect's `derivatives/phenotype/rawdata/ses-02_raw.json` and `.tsv` contain item text and responses for 5D-ASC (`DASC_*`, 94 items), MEQ30 (`MEQ30_*`, 30) and EDI (`EDI_*`, 16 columns), with non-missing data in all 62 rows, plus free-text experience prompts [V]. The 16 EDI columns are the 8 EDI items rated twice (`EDI_1_*`, `EDI_2_*`), so there are 140 item columns but 132 distinct items. ds006072 ships MEQ spreadsheets and item-level `meq_*` columns [V].

A CC0 dataset release does not necessarily license the underlying instrument. Cite the originals: [Studerus et al. 2010, PLoS ONE](https://doi.org/10.1371/journal.pone.0012412) (11-scale ASC), [Barrett et al. 2015, J Psychopharmacol](https://doi.org/10.1177/0269881115609019) (MEQ30), [Nour et al. 2016, Front Hum Neurosci](https://doi.org/10.3389/fnhum.2016.00269) (EDI) [B]. Instrument licence terms are [UNVERIFIED].

#### 3.3 Can these be given to LLMs?

Mechanically yes. Scientifically, self-report alone is weak evidence.

- Questionnaire profiles of eight open models did not match profiles derived from their generation behaviour ([2025, arXiv 2509.10078](https://arxiv.org/abs/2509.10078)) [S].
- Reviews report that models agree with both an item and its reverse, show fixed low or high rating habits and socially desirable skew, which can make Cronbach's alpha misleading ([systematic review, 2025, arXiv 2505.08245](https://arxiv.org/abs/2505.08245)) [S].
- A counter-position argues self-reports predict behaviour under some conditions ([2026, arXiv 2606.12730](https://arxiv.org/abs/2606.12730)) [S, findings not read].
- **Earlier precedent with internal perturbation:** [Skipper, Kuc, Cooper & Timmermann 2024, arXiv 2410.00257](https://arxiv.org/abs/2410.00257) manipulated attention weights in CLIP and FLAVA to simulate altered states and compared the resulting embedding spaces with altered-states questionnaires (ego dissolution and ASC scales) [S]. It is not a text LLM answering items, but any novelty claim must cite it.
- **Direct precedent:** "Can LLMs Get High?" prompted models into psilocybin, LSD, DMT, ayahuasca and mescaline personas, found MEQ30 scores rose sharply, and read this as reproduction of human descriptive patterns, not experience ([preprint, Research Square](https://www.researchsquare.com/article/rs-8682370/v1) [S]; [code](https://github.com/teddy4445/can_llm_get_high) [V]). The repo expects an "approved" Erowid export.

### 4. Introspection, self-model and consciousness benchmarks

- **Concept injection** (Lindsey, 2025, [arXiv 2601.01828](https://arxiv.org/abs/2601.01828)): inject a concept direction and ask whether the model notices. Claude models succeeded about 20% of the time at the best layer with no false positives, as quoted in an [open replication](https://github.com/feliciachen01/Introspection) [V for the quote].
- **That replication found almost nothing** in Qwen2.5 0.5B to 7B: across 7,000 injected trials, the grader found 1 success and a hand check 2 more; injection also raised "yes" to unrelated questions [V]. This is a hobby repo, not peer reviewed.
- **A second scaling study** found no robust awareness from 7B to 32B; only Qwen2.5-Coder-32B beat both controls (5/216), and that did not replicate down the size ladder ([bamdadd/introspection-scaling](https://github.com/bamdadd/introspection-scaling)) [V].
- **Mechanisms** (Macar et al., 2026, [arXiv 2603.21396](https://arxiv.org/abs/2603.21396); [code](https://github.com/safety-research/introspection-mechanisms)): modest detection with 0% false positives, absent in base models, arising from contrastive preference training (DPO) but not SFT, with MLPs at about 70% depth causally necessary and sufficient for detection [V from README]. The paper's main model is Gemma-3-27B, with OLMo-3.1-32B for training-stage analysis; it was published at ICML 2026 [S]. The repo README also reports that ablating refusal directions raises detection from 10.8% to 63.8% (false positives 0% to 7.3%) [V], which matters for any dose experiment.
- **Positive open-weight evidence:** Qwen2.5-Coder-32B-Instruct can detect concepts injected in an earlier turn; the signal shows in middle layers by logit lens and reaches about 39% sensitivity when the mechanism is explained to the model ([Pearson-Vogel et al. 2026, arXiv 2602.20031](https://arxiv.org/abs/2602.20031)) [S].
- **Perturbation recognition:** eight open models (8B to 36B) are asked to localise, detect and classify dropout or Gaussian noise applied to their activations, over swept strengths ([Fornasiere et al. 2026, arXiv 2604.17465](https://arxiv.org/abs/2604.17465); [code](https://github.com/lawzero-org/llm-dropout-noise-recognition) [V for code and design; paper not read]). This is the closest prior work to experiment seed 4.
- **Self-steering and state induction:** Qwen3-8B/32B given 40 steering vectors as callable tools ([Black & Bloom 2026](https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3); [code](https://github.com/UKGovernmentBEIS/llm-self-steering)) [S]; optimised inputs that push models' preferences up or down, called "AI drugs" ([CAIS, AI Wellbeing, ICML 2026](https://icml.cc/virtual/2026/77484)) [S]; valence injected by steering shifts later choices after the steering is off ([Berg & Kaiser 2026, arXiv 2609.35591](https://arxiv.org/abs/2609.35591)) [S].
- **Small-model positive result:** [mepotts/llm-introspection](https://github.com/mepotts/llm-introspection) reports a small above-chance *localisation* effect in `gemma-2-2b-it` (0.232 against 0.167 chance) while spontaneous verbal detection is near zero [V from README; hobby repo]. So "floor effects" depend on the measure.
- Other public code: [introspection_self_prediction](https://github.com/felixbinder/introspection_self_prediction) (Binder et al. 2024, [arXiv 2410.13787](https://arxiv.org/abs/2410.13787)); [introspection-adapters](https://github.com/safety-research/introspection-adapters) ([arXiv 2604.16812](https://arxiv.org/abs/2604.16812)); [SAD](https://github.com/LRudL/sad) situational awareness (Laine et al. 2024, CC BY 4.0); [mepotts/llm-introspection](https://github.com/mepotts/llm-introspection) (preregistered, confound-controlled, SAE-based) [all V]. [Open-weight masked introspection](https://arxiv.org/abs/2608.20569) (2026) scores self-reports against noise matched for effect on output and reports that they respond to a disturbance and its location but not its cause [S, not read].
- **Awareness and consciousness suites:** [AwarenessBench, ACL 2026](https://aclanthology.org/2026.acl-long.124/) (metacognition, self, social and situational awareness; 14,381 samples; code location [UNVERIFIED]) [S]. Indicator-property rubric: Butlin, Long et al. 2023, [arXiv 2308.08708](https://arxiv.org/abs/2308.08708) [B]. No validated public "consciousness benchmark" exists; GitHub candidates are tiny unreviewed projects.
- **Self and persona directions** (most useful as "ego" readouts): [Assistant Axis](https://github.com/safety-research/assistant-axis) (Lu et al. 2026, [arXiv 2601.10387](https://arxiv.org/abs/2601.10387)), with precomputed vectors for Gemma 2 27B, Qwen3 32B and Llama 3.3 70B; [persona_vectors](https://github.com/safety-research/persona_vectors); [refusal_direction](https://github.com/andyrdt/refusal_direction) [V].

### 5. Compute

#### 5.1 What this box can do (measured) [V]

Machine: 4 vCPU Xeon at 2.1 GHz with AVX-512, 15 GB RAM, no swap, about 25 GB free disk. Test: randomly initialised models with approximately the real architectures (no pretrained weights), float32, PyTorch 2.16 and transformers 5.27, KV-cached greedy decoding after a 64-token prompt, 16 tokens, **2 threads, while other jobs held load average at 6 to 10**. Treat these as rough lower bounds from one run.

| Shape | Params | tok/s plain | tok/s with a residual-add hook | Peak RSS |
|---|---|---|---|---|
| GPT-2 small | 124M | 21.0 | 17.4 | 1.5 GB |
| Gemma-3-270M-like | 268M | 9.8 | 8.1 | 2.5 GB |
| Pythia-410M-like | 405M | 7.8 | 7.8 | 2.5 GB |
| Qwen3-0.6B-like | 596M | 4.5 | 4.9 | 3.8 GB |
| Gemma-3-1B-like | 1.0B | 3.2 | 3.3 | 5.9 GB |
| Qwen3-1.7B-like | 1.7B | 2.0 | 2.0 | 8.8 GB |

- A steering hook costs little; the small gaps are within noise.
- **Set thread counts explicitly.** An earlier run with 4 threads on the loaded machine fell to 0.4 to 0.9 tok/s.
- Fits: forward-pass measures (questionnaire answers scored from next-token probabilities, entropy, logit lens) and small SAE work on GPT-2, Pythia, Gemma 270M/1B and Qwen 0.6B.
- Does not fit: full transcoder sets. `mwhanna/qwen3-4b-transcoders` is 57 GiB and the Gemma-2-2B 2.5M-feature CLT is 160 GiB ([Neuronpedia graph README](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/graph/README.md)) [V].
- This session could not reach download.pytorch.org, and huggingface.co is listed as unreachable for it, so **real weights cannot be fetched here** until the network policy changes.

#### 5.2 GPU options

- **NDIF** gives free remote access to hosted models through `nnsight`; Llama 3.1 405B needs an application ([nnsight docs](https://nnsight.net/tutorials/tutorials/get_started/start_remote_access/)) [S]. The hosted list changes (Llama 3.1, DeepSeek-R1 and gpt-oss-120b are mentioned), so call `nnsight.status()`. Backward passes and weight reads may need trusted access ([NNsight blog, 2026-11-20](https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/)) [S].
- **Colab free** GPUs have about 15 GB, enough for Gemma-2-2B graphs ([circuit-tracer README](https://github.com/decoderesearch/circuit-tracer)) [V].
- **Kaggle** (about 30 GPU-hours a week, a floating quota shown in account settings) ([Kaggle docs](https://www.kaggle.com/docs/efficient-gpu-usage)) and **Modal** ($30 monthly free compute, [pricing](https://modal.com/pricing)) [S].
- **RunPod Secure Cloud**, per GPU-hour: RTX 4090 about $0.89, L40S $1.09, A100 80GB $2.09 to $2.19, H100 $2.89 to $4.39 ([aggregators](https://computeprices.com/providers/runpod), [comparison](https://www.thundercompute.com/blog/runpod-pricing-vs-thunder-compute)) [S]. Sources disagree (RTX 4090 also quoted at $0.69, A100 80GB PCIe at $1.39 to $1.64, H100 PCIe at $2.19), so treat these as upper-middle estimates and check [runpod.io/pricing](https://www.runpod.io/pricing). Lambda prices not checked.

VRAM guide ([Neuronpedia inference README](https://github.com/hijohnnylin/neuronpedia/blob/main/apps/inference/README.md)) [V]: cached SAEs take under 1 GiB for Gemma-3-1B/4B/12B, 8.4 GiB for gpt-oss-20b and 16 GiB for Llama-3.1-8B; Qwen3.6-27B needs an 80 GB card. A 24 GB card covers Gemma 3 up to 4B comfortably and 12B with care [estimate].

#### 5.3 Three-month budget (my estimates; rates above, hours assumed)

| Scenario | Assumption | GPU cost |
|---|---|---|
| Lean | NDIF and free notebooks, plus 150 h of 4090 | about $135 |
| Standard | 400 h of 4090 plus 150 h of A100 80GB | about $680 |
| Standard + team demo | plus a 4090 server 8 h × 65 days | about $1,150 |
| Always-on demo | plus instead a 4090 24/7 for 90 days ($1,920) | about $2,600 |
| Heavy (27B to 70B, training new SAEs) | 500 h of H100 and up | $1,500 to $5,000 |

Add persistent storage (hundreds of GB if you keep transcoders or neuroimaging) and any API spend on LLM judges; I did not price either.

### 6. Hosting an interactive feature-editing model

| Option | What you get | Limits |
|---|---|---|
| [Neuronpedia](https://github.com/hijohnnylin/neuronpedia) (Apache 2.0), hosted | Dashboards, steering, graphs, NLA, no setup | 240 steer requests/hour on the API [S]; you do not control the model |
| Neuronpedia self-host | Webapp, Postgres, inference, graph, NLA services | Database starts empty; search explanations need an OpenAI key; at least 16 GB RAM recommended; one local inference server at a time [V] |
| Neuronpedia `apps/inference` alone | Standalone server: steering by SAE feature or raw vector, capture, Jacobian lens. vLLM backend on CUDA, eager CPU fallback, built on [interp-engine](https://github.com/decoderesearch/interp-engine) [V] | **Best starting point** |
| Own FastAPI + PyTorch hooks or [nnsight](https://github.com/ndif-team/nnsight) | Total control: ablate, clamp, rotate, noise, schedules | You build batching and UI |
| [EasySteer](https://github.com/ZJU-REAL/EasySteer) (Apache 2.0) | vLLM 0.29 fork with steering, OpenAI-compatible API, capture | Version-pinned fork overlay; its 10.8–22.3× speed-up is the authors' claim [V] |
| [vLLM-Hook / MIA](https://github.com/IBM/vLLM-Hook) (Apache 2.0) | Plugin for stock vLLM 0.32: read and steer internals | Young project [V] |
| llama.cpp server | `--control-vector`, layer range, LoRA; CPU-friendly; [repeng](https://github.com/vgel/repeng) exports GGUF vectors [V] | Additive vectors only at server level; no SAE clamping |
| Ollama | Easy serving | No activation-level interface in the Modelfile docs [V for docs grep]; unsuitable |
| [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) | Research hooks via `TransformerBridge` | **Breaking change:** `HookedTransformer.from_pretrained` was removed in 4.0; older tutorials fail [V] |
| Goodfire | [SDK](https://github.com/goodfire-ai/goodfire-sdk) documents the hosted "Ember" feature API | **Deprecated:** Goodfire's pages carry a February 2026 notice that the SAE demo interface and API are retired ([example](https://goodfire.ai/papers/understanding-and-steering-llama-3)) [S]. Do not use it; the open Llama SAE weights remain |

For a team: one inference server behind authentication, a small UI with "dose" sliders, every request logged with model revision, hook specification and seed, and a hard cap on steering norm. Steering can weaken safety behaviour ([activation steering compromises safety, 2025, arXiv 2509.22067](https://arxiv.org/abs/2509.22067) [S]), so keep it private.

## Established vs contested vs speculative

**Established**
- Residual additions, ablations and SAE-feature clamps causally change open-model behaviour; tooling is mature.
- The listed datasets exist, are CC0 or CC BY, and are downloadable.
- LLM questionnaire answers are highly sensitive to framing and response biases.

**Contested**
- Whether concept-injection "detection" is introspection or a shift toward "yes" and unusual-input flagging ([Eleos review](https://blog.eleosai.org/p/llm-introspection-where-are-we-now); [LessWrong re-examination](https://www.lesswrong.com/posts/zfgQCdnMBa3hBdzpL/introspection-or-entropy-re-examining-concept-injection-1)) [S].
- Whether SAE features are the right units. They reconstruct imperfectly, depend on width and sparsity, and Qwen-Scope covers only the residual stream.
- Whether psychedelic fMRI "entropy" and "desynchronisation" effects are robust beyond motion, small samples and preprocessing choices.

**Speculative**
- That any LLM perturbation is "like" a psychedelic.
- That changed self-report under perturbation says anything about phenomenal experience.
- That human receptor-map logic transfers to transformer layers.

**Hype and weak sources to discount:** GitHub "consciousness benchmarks", AI-written "sentience score" sites, and model-release aggregator blogs.

## Quantitative anchors

| Quantity | Value |
|---|---|
| ds003059 motion, LSD against placebo | FD 0.12 ± 0.05 vs 0.074 ± 0.032, p = 0.0002, n = 15 |
| ds006072 core sample | 7 people, 4 replicating |
| PsiConnect item-level responses | 62 rows × (94 ASC + 30 MEQ + 16 EDI) |
| OpenNeuro sizes | LSD 15 GB; PsiConnect 719 GB; psilocybin PFM 3.4 TB |
| Transcoder set sizes | Qwen3-4B 57 GiB; Gemma-2-2B CLT 160 GiB |
| SAE cache VRAM, Llama-3.1-8B | 16 GiB |
| CRM attribution graphs, Qwen3-1.7B | about 24 GB VRAM (8×), 40 GB+ (32×) |
| Concept-injection success | about 20% (Claude, quoted); 3 of 7,000 (Qwen2.5 0.5B–7B) |
| CPU decoding (loaded 4-core box) | 21 tok/s at 124M; 3 tok/s at 1B |

## Implications for the psychedelic-LLM programme

### Operational "drug" definitions

| Human notion | LLM operation | Measurable analogue |
|---|---|---|
| 5-HT2A gain increase, layer-specific | Multiply activations of a feature subset by gain g(layer), or lower attention/MLP gating temperature in chosen layers | Dose-response of output and activation entropy |
| Relaxed priors (REBUS; [Carhart-Harris & Friston 2019, Pharmacol Rev](https://doi.org/10.1124/pr.118.017160) [B]) | Down-weight high-frequency "prior" features or the late-layer contribution that pulls toward default continuations | Surprisal of outputs; reliance on context against parametric memory |
| Ego dissolution | Ablate or cap along the Assistant Axis; suppress self-referential features | EDI items by log-probability; pronoun use; self/other confusion tasks |
| Desynchronisation | Break cross-layer feature co-activation by resampling or rotating | Change in feature-correlation modularity |
| Mystical-type report | Steer features selected from trip-like text | MEQ30, **with** a matched sad, manic or poetic steering control |
| Durable change | LoRA update after training on perturbed-state outputs | Before/after trait drift; this is a different mechanism from acute steering |

### Experiment seeds

1. **Blinded dose-response.** Gemma-3-12B-IT; arms: feature gain, isotropic noise of matched norm, temperature, and prompt-only persona. Claim an effect only if it separates from all three controls.
2. **Report against mechanism.** For each dose, compare self-report items with NLA verbalisation and Jacobian-lens readout. Disagreement is the interesting result.
3. **Item-profile similarity.** Correlate the model's 132-item change vector (average the two EDI ratings) with PsiConnect's human ses-02 distribution (no placebo, so expectancy and scanner effects are included), against permuted-item and prompt-only baselines. This measures mimicry of report structure, not experience.
4. **Introspection under dose.** Run concept injection at zero and non-zero "dose" with false-positive trials. Needs DPO-trained models of adequate size; expect floor effects below about 7B for spontaneous verbal detection. Build on Fornasiere et al. 2026 and include factual-"no" controls against a shift toward "yes".
5. **Base against post-trained.** Perturb Gemma-3 PT and IT identically. If "dissolution" effects only appear as loss of the post-trained persona, the right description is persona loss.

### Where the analogy breaks

- No receptors, neuromodulators, body, or continuous recurrent dynamics. A receptor map cannot be "overlaid" on layers in any principled way.
- Acute activation edits vanish when the hook is removed. Durability needs weight changes.
- Models have read trip reports. Psychedelic-sounding text is expected from training data alone, so features selected from such text build in the conclusion.
- At high dose models produce gibberish. Loss of coherence is damage, not altered experience, unless matched noise does something different.
- Human and LLM "entropy" are different quantities. Compare directions of change at most.

### Premise corrections

- "LLMs are neural networks too" licenses using the same causal methods, not expecting the same effects.
- Psychedelics do not have fully "known mechanisms": 5-HT2A agonism is well supported, but the route from receptor to experience and lasting change is contested [B].
- "Editable neurons/features": SAE features are learned approximations, not neurons, and are missing for the newest models.
- The field is not empty (section 3.3 and the repos below).

## Repos, datasets and tools

All GitHub URLs below answered `git ls-remote` on 2026-12-25. Licences are from each repo's LICENSE header; "—" means no root LICENSE file was found. The two rows added by the fact-check answered `git ls-remote` the same day.

| URL | What | Licence |
|---|---|---|
| https://github.com/hijohnnylin/neuronpedia | Interpretability platform, self-hostable | Apache 2.0 |
| https://github.com/decoderesearch/interp-engine | Capture/steering engine under Neuronpedia | Apache 2.0 |
| https://github.com/decoderesearch/circuit-tracer | Attribution graphs and interventions | MIT |
| https://github.com/decoderesearch/SAELens | SAE loading and training; registry | MIT |
| https://github.com/TransformerLensOrg/TransformerLens | Hooked research interface | MIT |
| https://github.com/ndif-team/nnsight | Intervention library and NDIF client | MIT |
| https://github.com/ndif-team/ndif | NDIF server | MIT |
| https://github.com/stanfordnlp/pyvene | Declarative interventions | Apache 2.0 |
| https://github.com/vgel/repeng | Control vectors, GGUF export | MIT |
| https://github.com/IBM/activation-steering | Conditional activation steering | Apache 2.0 |
| https://github.com/IBM/AISteer360 | Steering toolkit | Apache 2.0 |
| https://github.com/ZJU-REAL/EasySteer | vLLM steering | Apache 2.0 |
| https://github.com/IBM/vLLM-Hook | vLLM internals plugin | Apache 2.0 |
| https://github.com/ggml-org/llama.cpp | CPU/GPU serving with control vectors | MIT |
| https://github.com/EleutherAI/sparsify | SAE/transcoder training | MIT |
| https://github.com/EleutherAI/pythia | Checkpointed small models | Apache 2.0 |
| https://github.com/OpenMOSS/Language-Model-SAEs | CRM with attention replacement | not checked |
| https://github.com/anthropics/jacobian-lens | Jacobian lens reference | Apache 2.0 |
| https://github.com/kitft/natural_language_autoencoders | NLA training and checkpoints | Apache 2.0 |
| https://github.com/kitft/nla-inference | NLA inference only | Apache 2.0 |
| https://github.com/safety-research/assistant-axis | Persona axis | — |
| https://github.com/safety-research/persona_vectors | Trait vectors | Apache 2.0 |
| https://github.com/andyrdt/refusal_direction | Difference-of-means direction method | Apache 2.0 |
| https://github.com/safety-research/introspection-mechanisms | Introspection circuits | — |
| https://github.com/safety-research/introspection-adapters | Behaviour self-report adapters | — |
| https://github.com/felixbinder/introspection_self_prediction | Self-prediction evals | — |
| https://github.com/LRudL/sad | Situational Awareness Dataset | CC BY 4.0 |
| https://github.com/bamdadd/introspection-scaling | Scaling replication | MIT |
| https://github.com/mepotts/llm-introspection | Confound-controlled introspection | MIT |
| https://github.com/feliciachen01/Introspection | Small-model replication | — |
| https://github.com/teddy4445/can_llm_get_high | Prompted "psychedelic" plus MEQ30 | MIT |
| https://github.com/l0d0v1c/psychedelicLLM | Mid-layer noise, rotation, shuffle "trips" on a French persona model | — |
| https://github.com/smilinTux/sktrip | Sampler-perturbation "trip" protocol (not activation-level) | GPL-3.0 |
| https://github.com/lawzero-org/llm-dropout-noise-recognition | Do models recognise noise/dropout in their activations | not checked |
| https://github.com/UKGovernmentBEIS/llm-self-steering | Self-steering with a vector menu | not checked |
| https://github.com/netneurolab/neuromaps | Brain-map toolbox | CC BY-NC-SA 4.0 |
| https://github.com/netneurolab/hansen_receptors | Receptor maps | CC BY-NC-SA 4.0 |
| https://github.com/nemarDatasets/nm001091 | DMT multimodal EEG | CC BY 4.0 |
| https://github.com/nemarDatasets/nm001094 | DMT natural-setting EEG | CC BY 4.0 |

Datasets: see the tables in section 2.

## Open questions / gaps (as of Dec 2026)

"Gap" means I did not find it; search coverage was limited, so confirm before claiming novelty.

1. A controlled, feature-level dose-response study framed on psychedelics, with matched-norm noise, temperature and prompt-only controls. (Related but not the same: Skipper et al. 2024 on attention in vision-language models; Black & Bloom 2026 on self-steering.)
2. Comparison of perturbed-LLM *item answers* with human item-level 5D-ASC/MEQ30/EDI data. (Narrow claim only: Skipper et al. 2024 already compared perturbed-model embeddings with altered-states questionnaires, and "Can LLMs Get High?" compared prompted text with Erowid reports.)
3. Concept-injection detection measured while a *separate* global background perturbation is varied. (The broader claim, detection against perturbation strength, is **not** a gap: Fornasiere et al. 2026 sweep noise and dropout strength, and injection-strength sweeps are routine.)
4. A psychometric instrument validated for LLM altered states, with measurement-invariance tests.
5. Jacobian-lens or NLA characterisation of globally perturbed states.
6. Acute against durable effects: whether training on a model's own perturbed outputs leaves lasting trait change. (Adjacent: fine-tuning on human drunk text changes safety behaviour, [Shetty et al., INLG 2026](https://aclanthology.org/2026.inlg-long.7/).)
7. Official or registry-listed feature tooling for Qwen3.6/3.8/4 (unofficial Qwen3.6-27B SAEs exist).
8. An open 5-MeO-DMT or ayahuasca neural dataset.
9. A preregistered shared protocol for "entropy" measures comparable across brain and model.
10. Permissioned, research-licensed trip-report corpus.

## Sources

Read directly (GitHub, S3): all repository URLs above; `https://s3.amazonaws.com/openneuro.org/` dataset listings, READMEs, `dataset_description.json` and phenotype files.

Search summaries or background (see tags):
- https://deepmind.google/blog/gemma-scope-2-helping-the-ai-safety-community-deepen-understanding-of-complex-language-model-behavior
- https://arxiv.org/abs/2605.11887 · https://arxiv.org/abs/2601.01828 · https://arxiv.org/abs/2603.21396 · https://arxiv.org/abs/2602.20031 · https://arxiv.org/abs/2608.20569
- https://arxiv.org/abs/2410.13787 · https://arxiv.org/abs/2604.16812 · https://arxiv.org/abs/2601.10387 · https://arxiv.org/abs/2308.08708
- https://arxiv.org/abs/2509.10078 · https://arxiv.org/abs/2505.08245 · https://arxiv.org/abs/2606.12730 · https://arxiv.org/abs/2509.22067
- https://transformer-circuits.pub/2026/workspace/index.html · https://transformer-circuits.pub/2026/nla/index.html
- https://aclanthology.org/2026.acl-long.124/
- https://www.researchsquare.com/article/rs-8682370/v1
- https://www.nature.com/articles/s41586-024-07624-5 · https://www.nature.com/articles/s41597-025-05189-0 · https://www.nature.com/articles/s41597-026-07312-1
- https://www.pnas.org/doi/10.1073/pnas.2218949120
- https://doi.org/10.1038/s41593-022-01186-3 · https://pmc.ncbi.nlm.nih.gov/articles/PMC5214625 · https://zenodo.org/record/3975561
- https://doi.org/10.1371/journal.pone.0012412 · https://doi.org/10.1177/0269881115609019 · https://doi.org/10.3389/fnhum.2016.00269 · https://doi.org/10.1124/pr.118.017160
- https://zenodo.org/records/3992359 · https://zenodo.org/records/18850897 · https://doi.org/10.5281/zenodo.23111171
- https://www.erowid.org/experiences/exp_about.cgi
- https://www.cpomagazine.com/digital/reddits-2026-api-changes-what-enterprise-data-and-privacy-teams-need-to-know/
- https://nnsight.net/tutorials/tutorials/get_started/start_remote_access/ · https://nnsight.net/blog/2026/11/20/opening-the-box-of-inkling-2-mini-using-nnsight-ndif/
- https://computeprices.com/providers/runpod · https://www.thundercompute.com/blog/runpod-pricing-vs-thunder-compute
- https://leanopstech.com/blog/best-open-weight-models-december-2026/
- https://blog.eleosai.org/p/llm-introspection-where-are-we-now · https://www.lesswrong.com/posts/zfgQCdnMBa3hBdzpL/introspection-or-entropy-re-examining-concept-injection-1

## Verification log (independent fact-check)

Checked 2026-12-25 by a second pass. "Repo" means the file was read in a fresh shallow clone. "Search" means a web-search summary, not the full page (arXiv and several sites are blocked here). All GitHub URLs in the report answered `git ls-remote`; none was removed.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Qwen3.5/3.6/3.8 sizes and dates; Qwen4-35B-A3B on 2026-12-04 | confirmed (Qwen4 Apache 2.0 could not be verified: no LICENSE file in repo) | https://github.com/QwenLM/Qwen3.6 , https://github.com/QwenLM/Qwen4 |
| 2 | Gemma 4 licence unknown | corrected: Apache 2.0 | https://opensource.googleblog.com/2026/03/gemma-4-expanding-the-gemmaverse-with-apache-20.html |
| 3 | No Gemma 4 row; feature tooling | corrected (added) | https://www.neuronpedia.org/gemma-4-31b , https://huggingface.co/decoderesearch |
| 4 | DeepSeek-V4.1-Flash is a December 2026 release | corrected: 2026-09-10, revised 2026-12-14; Mistral 5 on 12-17 confirmed | https://siliconangle.com/deepseek-releases-v4-1-flash-says-it-outperforms-flagship-v4-pro , https://www.infoworld.com/article/4263203 |
| 5 | SAELens registry has 171 releases; Qwen-Scope entries | confirmed | https://github.com/decoderesearch/SAELens |
| 6 | circuit-tracer transcoder list; Gemma-3 needs `nnsight`; Colab 15 GB | confirmed | https://github.com/decoderesearch/circuit-tracer |
| 7 | NLA checkpoints (four base models, about two-thirds depth) | confirmed | https://github.com/kitft/natural_language_autoencoders |
| 8 | Jacobian lens paper and Apache 2.0 code | confirmed | https://arxiv.org/abs/2607.15495 , https://github.com/anthropics/jacobian-lens |
| 9 | OpenNeuro subject counts, sizes, CC0 (all eight rows) | confirmed (S3 re-summed) | https://s3.amazonaws.com/openneuro.org |
| 10 | No open ayahuasca, 5-MeO-DMT or DMT EEG-fMRI dataset on OpenNeuro | confirmed (scan of 2,601 prefixes, descriptions and READMEs); elsewhere none found | same; search |
| 11 | ds003059 motion figures | confirmed | ds003059 README via S3 / OpenNeuroDatasets mirror |
| 12 | PsiConnect: 62 rows, 94 + 30 + 16 item columns, no missing values | confirmed; added: EDI is 8 items twice; open-label, no placebo | https://github.com/OpenNeuroDatasets/ds006110 , https://anzctr.org.au/ACTRN12621001375842.aspx |
| 13 | NEMAR nm001091, nm001094, nm000400 descriptions and CC BY 4.0 | confirmed | https://github.com/nemarDatasets/nm001091 and siblings |
| 14 | `hansen_receptors` has no licence | **corrected: CC BY-NC-SA 4.0** | https://github.com/netneurolab/hansen_receptors |
| 15 | Licence column of the repo table | corrected for ndif, can_llm_get_high (MIT), sktrip (GPL-3.0), interp-engine, two NLA repos (Apache 2.0) | each repo's licence file |
| 16 | Beliveau atlas data licence [UNVERIFIED] | could not fully verify (share-alike reported) | https://xtra.nru.dk/FS5ht-atlas |
| 17 | Erowid bars feeding reports into AI systems without permission | confirmed | https://www.erowid.org/experiences/exp_about.cgi |
| 18 | Reddit terms | could not verify against Reddit's own text | https://www.cpomagazine.com/digital/reddits-2026-api-changes-what-enterprise-data-and-privacy-teams-need-to-know/ |
| 19 | PsychonautWiki CC BY-SA 4.0 [UNVERIFIED] | could not verify | none found |
| 20 | Lindsey about 20% success, no false positives | confirmed | https://arxiv.org/abs/2601.01828 |
| 21 | Small-model replication: 3 of 7,000; scaling study 5/216 | confirmed (repo READMEs; the scaling repo records a corrected dosing bug in an earlier run) | https://github.com/feliciachen01/Introspection , https://github.com/bamdadd/introspection-scaling |
| 22 | Macar et al.: DPO, not SFT; MLPs at about 70% depth | confirmed; models identified | https://github.com/safety-research/introspection-mechanisms |
| 23 | arXiv 2602.20031 summary | confirmed, detail added | https://arxiv.org/abs/2602.20031 |
| 24 | arXiv 2509.10078, 2606.12730, 2509.22067 | confirmed | https://arxiv.org/abs/2509.10078 , https://arxiv.org/abs/2606.12730 , https://arxiv.org/abs/2509.22067 |
| 25 | "Can LLMs Get High?" design; repo expects an Erowid export | confirmed (preprint not read) | https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1 , https://github.com/teddy4445/can_llm_get_high |
| 26 | AwarenessBench, ACL 2026, 14,381 samples; code location [UNVERIFIED] | confirmed; code still not found | https://aclanthology.org/2026.acl-long.124/ |
| 27 | TransformerLens 4.0 removed `HookedTransformer.from_pretrained` | confirmed | https://github.com/TransformerLensOrg/TransformerLens |
| 28 | Neuronpedia VRAM figures, transcoder sizes, CRM VRAM, self-host notes | confirmed | https://github.com/hijohnnylin/neuronpedia |
| 29 | Neuronpedia 240 steer requests/hour | confirmed | https://docs.neuronpedia.org/steering |
| 30 | EasySteer (vLLM 0.29, 10.8 to 22.3x claim), vLLM-Hook (0.32), no activation interface in Ollama docs | confirmed | https://github.com/ZJU-REAL/EasySteer , https://github.com/IBM/vLLM-Hook , https://github.com/ollama/ollama |
| 31 | Goodfire service status [UNVERIFIED] | corrected: hosted SAE API deprecated February 2026 | https://goodfire.ai/papers/understanding-and-steering-llama-3 |
| 32 | Kaggle 30 h/week, Modal $30/month [UNVERIFIED] | confirmed by search (Kaggle quota floats) | https://modal.com/pricing , https://www.kaggle.com/docs/efficient-gpu-usage |
| 33 | RunPod prices | could not verify exactly; sources disagree | https://www.runpod.io/pricing |
| 34 | gpt-oss licence and sizes; Llama table ends at Llama 4 | confirmed | https://github.com/openai/gpt-oss , https://github.com/meta-llama/llama-models |
| 35 | Gap 3 (detection against perturbation dose) | **corrected: largely taken**; narrowed | https://arxiv.org/abs/2604.17465 |
| 36 | Gaps 1 and 2 (psychedelic-framed perturbation, comparison with human instruments) | narrowed: partial prior work | https://arxiv.org/abs/2410.00257 |
| 37 | Gap 7 (no tooling for Qwen3.6+) | narrowed: community Qwen3.6-27B SAEs | https://huggingface.co/caiovicentino1/qwen36-27b-sae-multilayer |
| 38 | Gaps 4, 5, 6, 8, 9, 10 | no counter-example found in limited searching; not proof of novelty | search |

**Not re-checked:** the CPU speed and memory measurements in 5.1; the NDIF hosted-model list and the 2026-11-20 NNsight blog; the exact Gemma Scope 2 announcement date; questionnaire instrument licences; the unnamed "Psychedelic Data Society".
