# Repository catalogue

258 public GitHub repositories found by the research sweep, each confirmed to exist with `git ls-remote` by the agent that listed it. Grouped by the report that first cited it (see `../reports/`). Descriptions are the researching agent's one-line summaries, not the repo owners' words. `manifest.txt` records the exact commits cloned for study; `clone_all.sh` re-clones them.

## 01. Anthropic: J-space, introspection, welfare

- [acsresearch/latent-introspection-code](https://github.com/acsresearch/latent-introspection-code) — Code for Latent Introspection (arXiv:2602.20031), detection of prior concept injections. MIT.
- [adamkarvonen/activation_oracles](https://github.com/adamkarvonen/activation_oracles) — Supervised activation oracles trained using NLA outputs. MIT.
- [ai-native-engineer/anthropic-mirror](https://github.com/ai-native-engineer/anthropic-mirror) — Dated public mirror of Anthropic research pages and system-card PDFs (snapshot 10 Nov 2026 plus later cards) — the route used here to read primary text while transformer-circuits.pub and arxiv.org wer
- [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens) — Official J-lens code plus Anthropic's prompt/eval sets (capacity, ignition, selectivity, verbal report JSONs in data/experiments). Apache-2.0.
- [arthurpanhku/j7scope](https://github.com/arthurpanhku/j7scope) — Self-hosted observatory for J-lens readouts, activation patching and replayable traces; research preview, validated only on SmolLM2-135M on CPU. Apache-2.0.
- [bamdadd/introspection-scaling](https://github.com/bamdadd/introspection-scaling) — Qwen2.5 size-ladder reproduction of Lindsey 2025: no robust detection 7B-32B, one marginal cell (Coder-32B 5/216) that fails to replicate; documents a dosing bug that produced a spurious null. MIT.
- [camilablank/workspace-bench](https://github.com/camilablank/workspace-bench) — WorkspaceBench: scores any activation-reading lens on whether readouts carry a hidden bridge fact/intermediate/trait, against guesser and prompt-only floors.
- [decoderesearch/circuit-tracer](https://github.com/decoderesearch/circuit-tracer) — Circuit-tracer under the Decode Research org (same HEAD as the safety-research copy).
- [eric-tramel/jlens-mood](https://github.com/eric-tramel/jlens-mood) — Mood/affect readout through the J-lens. MIT.
- [Extraltodeus/J-Wash](https://github.com/Extraltodeus/J-Wash) — J-space manipulation utility. Apache-2.0.
- [feliciachen01/Introspection](https://github.com/feliciachen01/Introspection) — Independent introspection probes.
- [Festyve/jspace-viz](https://github.com/Festyve/jspace-viz) — J-space visualisation tooling. Apache-2.0.
- [igorbarshteyn/jlens-gguf](https://github.com/igorbarshteyn/jlens-gguf) — GGUF J-lens with live steering. Apache-2.0.
- [kitft/natural_language_autoencoders](https://github.com/kitft/natural_language_autoencoders) — Natural Language Autoencoders — unsupervised natural-language explanations of activations, including released open-model NLAs. Apache-2.0.
- [migueldeguzman/jspace](https://github.com/migueldeguzman/jspace) — Qwen3.5-4B J swap 59%; GPT2-XL goal ablation 0/40 vs up to 70% control.
- [opitaru-sys/bliss-attractor-study](https://github.com/opitaru-sys/bliss-attractor-study) — Independent attractor study: no bliss attractor in Opus 4.8/Fable 5 self-conversation rooms; closes by verbatim echo ritual (duplication 0.000 -> 0.615-0.818).
- [recursivelabsai/Mapping-Spiritual-Bliss-Attractor](https://github.com/recursivelabsai/Mapping-Spiritual-Bliss-Attractor) — Attempt to map the spiritual bliss attractor. MIT.
- [safety-research/assistant-axis](https://github.com/safety-research/assistant-axis) — Assistant Axis code (275 archetypes; away-steering produces theatrical/mystical/poetic registers at extremes).
- [safety-research/circuit-tracer](https://github.com/safety-research/circuit-tracer) — Attribution graphs / circuit tracing (open-sourced May 2025).
- [safety-research/introspection-adapters](https://github.com/safety-research/introspection-adapters) — Shenoy et al. LoRA adapters that make finetuned models self-report learned behaviours; SOTA on AuditBench across 56 models.
- [safety-research/introspection-mechanisms](https://github.com/safety-research/introspection-mechanisms) — Macar et al. (ICML 2026) code: gate features, refusal abliteration 10.8->63.8% detection, trained bias vector; Gemma/OLMo.
- [safety-research/jpp_lens](https://github.com/safety-research/jpp_lens) — J++ lens (Ayonrinde & Lindsey, Oct 2026): clustered LRP backward pass + readout filter; recall@10 55.2% on Qwen3.6-27B vs 35.7% J, 37.7% R. Apache-2.0.
- [safety-research/multi-agent-welfare-regard](https://github.com/safety-research/multi-agent-welfare-regard) — Welfare-regard evaluations across 5 models and 7 settings (arXiv:2611.10017).
- [safety-research/persona_vectors](https://github.com/safety-research/persona_vectors) — Persona vectors (evil/sycophancy/hallucination), preventative steering, data flagging. Apache-2.0.
- [safety-research/petri](https://github.com/safety-research/petri) — Automated auditing agent used in Anthropic behaviour and welfare audits.
- [saman-rahbar/ignition-index](https://github.com/saman-rahbar/ignition-index) — Ignition Index across 12 models and 5 families; Huginn-3.5B shows 2.12x more ignition along its recurrence axis.
- [senku14x/workspace-structure](https://github.com/senku14x/workspace-structure) — Qwen3.6-27B and OLMo-3-32B probes plus a detailed critical read of the paper (by-construction argument, logit-lens baselines); AI-assisted and unreviewed, but contains the full extracted paper text.
- [smilinTux/sktrip](https://github.com/smilinTux/sktrip) — Sampler-parameter 'substances' (temperature/top-p as dose). Decoding-level only. GPL-3.0.
- [solarkyle/jspace](https://github.com/solarkyle/jspace) — Gemma-4-12B error prediction (LODO 0.789 vs 0.731), a FAILED preregistered universal-transfer test (-0.016), and an exploratory n=1 finding that abliteration amplifies 4/5 covert emotion readouts. MIT
- [stdlogits/neuron-lens](https://github.com/stdlogits/neuron-lens) — Neuron-level readout catalogue for Qwen3-8B and Gemma 4 12B; directly useful for neuron-level editing. MIT.
- [teddy4445/can_llm_get_high](https://github.com/teddy4445/can_llm_get_high) — Code for 'Can LLMs Get High?' (Ben-Zion, Simon & Lazebnik): 5 models x 6 conditions x 100 samples, MEQ-30 scoring. Prompt-level only, no activation access. MIT.
- [Thibault-GAREL/J-space](https://github.com/Thibault-GAREL/J-space) — Small independent J-space implementation.
- [thomaschlt/global-workspace-repro](https://github.com/thomaschlt/global-workspace-repro) — Independent reproduction attempt of the workspace paper.
- [twhume/jlens-live](https://github.com/twhume/jlens-live) — Live J-lens readout UI.
- [UKGovernmentBEIS/vllm-lens](https://github.com/UKGovernmentBEIS/vllm-lens) — Lens readouts inside vLLM — practical for scaling perturbation sweeps. MIT.
- [viznu/jspace-obfuscation](https://github.com/viznu/jspace-obfuscation) — Probes accessibility/evasion of J-space readouts.
- [WeZZard/jlens-qwen36](https://github.com/WeZZard/jlens-qwen36) — MLX implementation of the J-lens for Qwen3.6. Apache-2.0.
- [xiangchensong/jacobian-lens-open-frontier](https://github.com/xiangchensong/jacobian-lens-open-frontier) — Replication on DeepSeek-V4-Flash (304B) and GLM-5.2 (753B); band/ignition/causal role reproduce, selectivity does not. Apache-2.0.

## 02. AI-consciousness field

- [agencyenterprise/endogenous-steering-resistance](https://github.com/agencyenterprise/endogenous-steering-resistance) — AE Studio steering-resistance code and numbers (Apache-2.0)
- [AI-Santiago/KAware](https://github.com/AI-Santiago/KAware) — Agent self-knowledge benchmark
- [ebrahemahmad700/llm-consciousness-audit](https://github.com/ebrahemahmad700/llm-consciousness-audit) — HOT-2 probe audit on Qwen2.5 7B/72B (MIT)
- [Eleos-AI-Research/llm_introspection_where_are_we_now](https://github.com/Eleos-AI-Research/llm_introspection_where_are_we_now) — Nine introspection experiments with data, including identity ablation and the OLMo stage ladder (MIT)
- [eswarkumar-code/consciousness-self-report-study](https://github.com/eswarkumar-code/consciousness-self-report-study) — Self-report stability study (MIT)
- [freddie-freeloader/machinic-psychopharmacology](https://github.com/freddie-freeloader/machinic-psychopharmacology) — Antagonist, partial-agonist and gain operators, run on synthetic data only (MIT)
- [kameshkanna/jspace](https://github.com/kameshkanna/jspace) — Workspace replication on Qwen and Llama (MIT)
- [kdudzic/llm-consciousness-cluster-decomposition](https://github.com/kdudzic/llm-consciousness-cluster-decomposition) — Valence/phenomenality/continuity decomposition of the cluster (no licence file found)
- [l0d0v1c/psychedelicLLM](https://github.com/l0d0v1c/psychedelicLLM) — Noise, rotation and shuffle perturbations of middle layers (no licence file found)
- [LRudL/sad](https://github.com/LRudL/sad) — Situational Awareness Dataset (CC-BY-4.0)
- [mepotts/llm-introspection](https://github.com/mepotts/llm-introspection) — Confound-controlled introspection study on gemma-2-2b with SAEs (MIT)
- [nicemolt/am-i-conscious](https://github.com/nicemolt/am-i-conscious) — Consciousness self-report ranges for 40 models (no licence file found)
- [OpenCausaLab/Awesome-LLM-Consciousness](https://github.com/OpenCausaLab/Awesome-LLM-Consciousness) — Paper list for the LLM-consciousness survey (Apache-2.0)
- [riverjim-web/I-Spy-At-Home](https://github.com/riverjim-web/I-Spy-At-Home) — Pre-registered prefill-ownership test (MIT)
- [somvy/rogue_scalpel](https://github.com/somvy/rogue_scalpel) — Random and SAE steering effects on safety; source for random-vector controls (MIT)
- [Surgoz/sleeping-llm](https://github.com/Surgoz/sleeping-llm) — PCI port to LLMs with retraction and claim ledger (MIT)
- [thejaminator/consciousness_cluster](https://github.com/thejaminator/consciousness_cluster) — Consciousness Cluster fine-tuning and evaluation datasets
- [UKGovernmentBEIS/llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering) — AISI 40-'drug' steering library, tasks and full logs for Qwen3-8B/32B (no licence file found)
- [valen-research/Pain-axis](https://github.com/valen-research/Pain-axis) — Pain vectors for 25 models with controls (MIT)
- [varchasayya-alt/llm-consciousness-indicators-negative-results](https://github.com/varchasayya-alt/llm-consciousness-indicators-negative-results) — Pre-registered null programme on consciousness indicators (MIT)
- [vgel/open-source-introspection](https://github.com/vgel/open-source-introspection) — Earlier code for the past-injection paper
- [victorgodet/llm-experiments](https://github.com/victorgodet/llm-experiments) — Injection localisation task (no licence)
- [yale-nlp/LLM-Metacognition](https://github.com/yale-nlp/LLM-Metacognition) — Metacognition survey list (MIT)
- [Zak-Hussain/HOT-LLMs](https://github.com/Zak-Hussain/HOT-LLMs) — Higher-order indicator analyses (no licence file found)

## 03. Lossfunk, independents, small labs

- [cneckar/neuromod-llm-poc](https://github.com/cneckar/neuromod-llm-poc) — Drug-analogue neuromodulation packs with placebo design (MIT)
- [Cogitate-consortium/cogitate-data](https://github.com/Cogitate-consortium/cogitate-data) — Cogitate adversarial-collaboration data documentation
- [danilo-znamerovszkij/c-atlas](https://github.com/danilo-znamerovszkij/c-atlas) — Consciousness Atlas with Kuhn taxonomy JSON; no licence file
- [Lossfunk/authority-bias](https://github.com/Lossfunk/authority-bias) — Deference direction removal and attribution patching (MIT)
- [Lossfunk/consciousness-sweep](https://github.com/Lossfunk/consciousness-sweep) — Agent literature sweep on awareness vs use of information, with results export
- [Lossfunk/Denoising-models-illusion-representations](https://github.com/Lossfunk/Denoising-models-illusion-representations) — Probe, ablate and inject code for perceptual illusions in vision models
- [Lossfunk/formalizing-consciousness](https://github.com/Lossfunk/formalizing-consciousness) — Lossfunk framework page and talk slides
- [Lossfunk/scene-memory-tpr](https://github.com/Lossfunk/scene-memory-tpr) — Editing a recurrent network's memory with a tensor-product model
- [Lossfunk/verbalizing-eval-awareness](https://github.com/Lossfunk/verbalizing-eval-awareness) — Verbalized evaluation-awareness study
- [nulone/sae-consciousness-steering-pitfalls](https://github.com/nulone/sae-consciousness-steering-pitfalls) — Pitfalls of SAE 'consciousness feature' steering
- [oelmiedany/perturbative-llm-cognition](https://github.com/oelmiedany/perturbative-llm-cognition) — Perturbed-transformer article and chat code
- [paraschopra/invertedpassion-notes](https://github.com/paraschopra/invertedpassion-notes) — Chopra's archived notes including consciousness
- [Rodrigo-Motta/trippin-transformers](https://github.com/Rodrigo-Motta/trippin-transformers) — Entropic-brain style altered-state tests on LLMs
- [uzaymacar/introspective-awareness](https://github.com/uzaymacar/introspective-awareness) — Open-model replication of injected-thought experiments

## 04. Interpretability and neuron-editing toolbox

- [AlignmentResearch/tuned-lens](https://github.com/AlignmentResearch/tuned-lens) — Tuned lens (MIT)
- [andyrdt/refusal_direction](https://github.com/andyrdt/refusal_direction) — Refusal direction paper code (Apache-2.0)
- [arthurmateu/neuron-golf](https://github.com/arthurmateu/neuron-golf) — Full neuron census, mood tests, GGUF bake
- [Cuuper22/em-neurons](https://github.com/Cuuper22/em-neurons) — Preregistered negative result on legible-neuron account of misalignment
- [decoderesearch/SAELens](https://github.com/decoderesearch/SAELens) — SAE loading/training incl. Gemma Scope 2, Qwen-Scope, Llama Scope
- [guidelabs/steerling](https://github.com/guidelabs/steerling) — Steerling-8B interpretable diffusion LM with concept steering
- [hijohnnylin/neuronpedia](https://github.com/hijohnnylin/neuronpedia) — Neuronpedia platform, API, steering (Apache-2.0)
- [jcpsimmons/persona-neurons](https://github.com/jcpsimmons/persona-neurons) — Qwen3.8-27B single-neuron persona hunt
- [jcpsimmons/skrrt](https://github.com/jcpsimmons/skrrt) — One-command persona-neuron search and mixing (MIT)
- [jennyqueenofswords/qwen-neuron-lab](https://github.com/jennyqueenofswords/qwen-neuron-lab) — Blind-tested 'selves' neurons in Qwen3.5-4B
- [justinrhowell/neuron-steering](https://github.com/justinrhowell/neuron-steering) — Single-neuron persona recipe with random controls and registry
- [kmeng01/memit](https://github.com/kmeng01/memit) — MEMIT mass editing (MIT)
- [kmeng01/rome](https://github.com/kmeng01/rome) — ROME weight editing (MIT)
- [lyramakesmusic/neuron-explorer](https://github.com/lyramakesmusic/neuron-explorer) — Steering-first neuron explorer for Qwen3.5-4B (MIT); likely the user's 'coin model' tool
- [ndif-team/nnsight](https://github.com/ndif-team/nnsight) — Tracing/intervention with remote NDIF execution (MIT)
- [ndif-team/nnterp](https://github.com/ndif-team/nnterp) — Unified module naming over nnsight
- [nrimsky/CAA](https://github.com/nrimsky/CAA) — Contrastive Activation Addition (MIT)
- [oEdyb/neuron-lab](https://github.com/oEdyb/neuron-lab) — Chat UI for neuron steering on small Qwen/Gemma/Ministral
- [openai/circuit_sparsity](https://github.com/openai/circuit_sparsity) — Weight-sparse interpretable transformers
- [p-e-w/heretic](https://github.com/p-e-w/heretic) — Automated abliteration and trait removal (AGPL-3.0, archived)
- [roeehendel/icl_task_vectors](https://github.com/roeehendel/icl_task_vectors) — Task vectors
- [saprmarks/dictionary_learning](https://github.com/saprmarks/dictionary_learning) — Dictionary training (MIT)
- [stanfordnlp/pyvene](https://github.com/stanfordnlp/pyvene) — Declarative interventions (Apache-2.0)
- [steering-vectors/steering-vectors](https://github.com/steering-vectors/steering-vectors) — Steering vector library (MIT)
- [TransformerLensOrg/TransformerLens](https://github.com/TransformerLensOrg/TransformerLens) — Hooks, caching, patching (MIT)
- [trevor050/evil-qwen](https://github.com/trevor050/evil-qwen) — Controlled blind-scored replication of the two-neuron recipe
- [vgel/repeng](https://github.com/vgel/repeng) — Control vectors (MIT)
- [wmayner/persona-neurons](https://github.com/wmayner/persona-neurons) — Qwen3-8B neuron sufficiency/necessity study
- [ZJU-REAL/EasySteer](https://github.com/ZJU-REAL/EasySteer) — vLLM-based steering at scale (Apache-2.0)

## 05. Theories of consciousness

- [cnidrs/global-workspace-in-llms](https://github.com/cnidrs/global-workspace-in-llms) — Section-tagged summary of the J-space paper
- [Cogitate-consortium/cogitate-msp1](https://github.com/Cogitate-consortium/cogitate-msp1) — COGITATE analysis code
- [Imperial-MIND-lab/integrated-info-decomp](https://github.com/Imperial-MIND-lab/integrated-info-decomp) — Python package for Integrated Information Decomposition (BSD-3-Clause)
- [iTCf/PCIcalc](https://github.com/iTCf/PCIcalc) — Lempel-Ziv PCI following Casarotto 2016
- [jbloomAus/SAELens](https://github.com/jbloomAus/SAELens) — Sparse-autoencoder training and loading
- [levitation/attention-schema-theory-experiment](https://github.com/levitation/attention-schema-theory-experiment) — Attention-schema agent experiments (MPL-2.0)
- [neuropsychology/NeuroKit](https://github.com/neuropsychology/NeuroKit) — General complexity and entropy measures
- [NullLabTests/jlens-workspace](https://github.com/NullLabTests/jlens-workspace) — Third-party J-lens workspace code
- [philkre/synergistic-cores](https://github.com/philkre/synergistic-cores) — PhiID synergy/redundancy on attention heads, Gemma-3 and Qwen3 reproduction
- [pmediano/EntRate](https://github.com/pmediano/EntRate) — Entropy-rate estimation
- [pmediano/PhiID](https://github.com/pmediano/PhiID) — Original PhiID code (BSD-3-Clause)
- [pmediano/ReconcilingEmergences](https://github.com/pmediano/ReconcilingEmergences) — Causal-emergence measures
- [renzocom/PCIst](https://github.com/renzocom/PCIst) — State-transition Perturbational Complexity Index (GPL-3.0)
- [wmayner/pyphi](https://github.com/wmayner/pyphi) — Exact IIT Phi for very small systems

## 06. Self, ego dissolution, altered states

- [Biniruprojects/ego-dissolution-dmf](https://github.com/Biniruprojects/ego-dissolution-dmf) — Small unreviewed mean-field model of 5-HT2A plus NMDA action; MIT
- [cognitive-neuroplasticity-lab/psilocybin_repo2-functional-connectivity-variability](https://github.com/cognitive-neuroplasticity-lab/psilocybin_repo2-functional-connectivity-variability) — Variability analysis of ds006072; MIT
- [IBM-Labs/activation-steering](https://github.com/IBM-Labs/activation-steering) — Activation steering library; Apache-2.0
- [jbloomAus/SAEDashboard](https://github.com/jbloomAus/SAEDashboard) — Feature dashboards; MIT
- [netneurolab/neuromaps](https://github.com/netneurolab/neuromaps) — Receptor and brain map comparison; CC BY-NC-SA 4.0
- [phenx-inc/jscope](https://github.com/phenx-inc/jscope) — Read/write workspace concepts on Qwen; MIT
- [Pneumaethylamine/psilocybin_hierarchy](https://github.com/Pneumaethylamine/psilocybin_hierarchy) — Psilocybin fMRI hierarchy analysis; MIT
- [the-virtual-brain/tvb-root](https://github.com/the-virtual-brain/tvb-root) — Whole-brain simulator; see repo for licence

## 07. Psychedelic pharmacology

- [AllenInstitute/AllenSDK](https://github.com/AllenInstitute/AllenSDK) — Access to Allen Brain Atlas and Neuropixels ecephys data including OpenScope datasets (home programme of the psilocybin visual change-detection study)
- [brian-team/brian2](https://github.com/brian-team/brian2) — Spiking neural network simulator (CeCILL-2.1) underlying dendrify
- [decolab/fastdmf](https://github.com/decolab/fastdmf) — Fast dynamic mean-field whole-brain model (Deco lab) — framework used for receptor-informed whole-brain psychedelic simulations
- [EleutherAI/sae](https://github.com/EleutherAI/sae) — Alternative sparse autoencoder implementation (MIT)
- [netneurolab/hansen_receptors](https://github.com/netneurolab/hansen_receptors) — Code and data for the human neurotransmitter receptor atlas including 5-HT2A PET maps; canonical receptor-distribution resource for receptor-informed modelling
- [neuronsimulator/nrn](https://github.com/neuronsimulator/nrn) — NEURON simulator — detailed multi-compartment layer-5 pyramidal neuron models with separate apical/basal compartments
- [Odanson/Complexity-Measures-Consciousness-Analysis](https://github.com/Odanson/Complexity-Measures-Consciousness-Analysis) — Lempel-Ziv and statistical-complexity analysis code for consciousness states, including intracranial EEG
- [Poirazi-Lab/dendrify](https://github.com/Poirazi-Lab/dendrify) — Python framework for adding dendritic compartments to spiking network models on Brian2 — the practical bridge for testing apical-amplification ideas computationally
- [RevivedSoul37/AI-psycadelics](https://github.com/RevivedSoul37/AI-psycadelics) — Pre-existing tiny/unstarred attempt at exactly this programme's question (psychedelic-inspired neural dynamics in LLMs) — worth reading as prior art, not as method
- [sirimullalab/biasNet](https://github.com/sirimullalab/biasNet) — Scaffold analysis of ligands causing GPCR biased signalling (MIT) — directly relevant to the Gq/Gi/beta-arrestin dispute
- [VincentBt/A-multiscale-approach-to-psychedelics-based-on-the-circular-inference-framework_IMPLEMENTATION](https://github.com/VincentBt/A-multiscale-approach-to-psychedelics-based-on-the-circular-inference-framework_IMPLEMENTATION) — MATLAB implementation of Leptourgos et al.'s circular-inference account of hallucinations — a concrete generative model of drug-induced percepts

## 08. Psychedelic systems neuroscience

- [alberto-liardi/NuMIT](https://github.com/alberto-liardi/NuMIT) — Null-model normalisation for information measures (BSD-3)
- [anders-s-olsen/CopBET](https://github.com/anders-s-olsen/CopBET) — Copenhagen Brain Entropy Toolbox; MATLAB with partial Python port of 12-13 entropy metrics on time x region arrays
- [artipago/Travelling-waves-EEG-2.0](https://github.com/artipago/Travelling-waves-EEG-2.0) — EEG travelling-wave quantification (CC0)
- [CSchoel/nolds](https://github.com/CSchoel/nolds) — DFA, Lyapunov and sample entropy in Python
- [eamico/Psilocybin_fingerprints](https://github.com/eamico/Psilocybin_fingerprints) — Connectome fingerprinting under psilocybin (MIT)
- [epilefelipe/sleeping-llm](https://github.com/epilefelipe/sleeping-llm) — LLM lesion and PCI harness with public self-retraction of its PCI interpretation (MIT)
- [fooof-tools/fooof](https://github.com/fooof-tools/fooof) — Separates 1/f and oscillatory spectral components
- [HopkinsPsychedelic/connectome_harmonic_core](https://github.com/HopkinsPsychedelic/connectome_harmonic_core) — Connectome harmonic analysis pipeline (CHAP)
- [HopkinsPsychedelic/CopBET_Python](https://github.com/HopkinsPsychedelic/CopBET_Python) — Python wrapper for CopBET (GPL-3.0)
- [juanitacabral/LEiDA_Psilocybin](https://github.com/juanitacabral/LEiDA_Psilocybin) — LEiDA brain-state dynamics code for psilocybin data
- [LindenParkesLab/nctpy](https://github.com/LindenParkesLab/nctpy) — Network control theory toolbox in Python (MIT)
- [marimeireles/rep-synergy-llm](https://github.com/marimeireles/rep-synergy-llm) — Second reproduction of the LLM synergistic core paper
- [MICA-MNI/BrainSpace](https://github.com/MICA-MNI/BrainSpace) — Cortical gradient toolbox, usable on head-by-head affinity matrices
- [raphaelvallat/antropy](https://github.com/raphaelvallat/antropy) — Python entropy and complexity measures
- [razilab/psiconnect](https://github.com/razilab/psiconnect) — PsiConnect analysis code (Stoliker 2026)
- [singlesp/DMT_NCT](https://github.com/singlesp/DMT_NCT) — Time-resolved DMT control energy (Singleton 2025)
- [singlesp/energy_landscape](https://github.com/singlesp/energy_landscape) — LSD/psilocybin network control energy code (Singleton 2022)
- [timmer500/DMT_Imaging](https://github.com/timmer500/DMT_Imaging) — DMT EEG-fMRI scripts and parcellated data (Timmermann 2023)

## 09. Phenomenology and language

- [diegodav/ASDB_Analysis](https://github.com/diegodav/ASDB_Analysis) — Altered States Database analysis; MIT
- [dlundgaard/QuantitativePhenomenology](https://github.com/dlundgaard/QuantitativePhenomenology) — Trip-report embedding thesis; no licence
- [konstakm/psychedelics_vs_meditation_nlp](https://github.com/konstakm/psychedelics_vs_meditation_nlp) — Psychedelic vs meditation report NLP; no licence
- [povilaskarvelis/psygraphs](https://github.com/povilaskarvelis/psygraphs) — Semantic and structural speech graphs; licence unknown
- [psychonautwiki/bifrost](https://github.com/psychonautwiki/bifrost) — PsychonautWiki substance API; MIT code
- [romybeaute/MOSAICapp](https://github.com/romybeaute/MOSAICapp) — Topic modelling of phenomenological reports; MIT per search
- [stafawashere/psychedelic-vision-study](https://github.com/stafawashere/psychedelic-vision-study) — Diffusion-model psychedelic geometry study; MIT code
- [stanfordnlp/axbench](https://github.com/stanfordnlp/axbench) — Steering benchmark; Apache-2.0
- [STANG-lab/Semantic-Graphs](https://github.com/STANG-lab/Semantic-Graphs) — Semantic and structural speech graphs; licence unknown

## 10. Clinical and regulatory

- [andyzoujm/representation-engineering](https://github.com/andyzoujm/representation-engineering) — Representation engineering (MIT)
- [dcr-unibe-ch/PsyNamic](https://github.com/dcr-unibe-ch/PsyNamic) — Model-based living review of psychedelic psychiatry trials; no licence listed
- [FailSpy/abliterator](https://github.com/FailSpy/abliterator) — Direction ablation (MIT)
- [OpenMOSS/Llamascopium](https://github.com/OpenMOSS/Llamascopium) — SAE training and analysis; licence not checked
- [OpenNeuroDatasets/ds003059](https://github.com/OpenNeuroDatasets/ds003059) — LSD multimodal imaging dataset
- [OpenNeuroDatasets/ds006072](https://github.com/OpenNeuroDatasets/ds006072) — Psilocybin precision fMRI dataset
- [PaulPauls/llama3_interpretability_sae](https://github.com/PaulPauls/llama3_interpretability_sae) — End-to-end Llama 3.2 SAE pipeline (MIT)

## 11. Prior art: psychedelics in ANNs

- [albanana321/dmt-fmri-kuramoto-simulation](https://github.com/albanana321/dmt-fmri-kuramoto-simulation) — Student Kuramoto model of DMT fMRI (MIT)
- [awjuliani/serotonin-ebm](https://github.com/awjuliani/serotonin-ebm) — Dual-receptor 5-HT1A/2A landscape simulation (MIT)
- [colinbredenberg/oneirogen-hypothesis](https://github.com/colinbredenberg/oneirogen-hypothesis) — Wake-Sleep psychedelic model with interp, noise and excitability modes (MIT)
- [Confirm-Solutions/dreamy](https://github.com/Confirm-Solutions/dreamy) — Fluent feature maximisation (dreaming) for language models (MIT)
- [decolab/pnas-neuromod](https://github.com/decolab/pnas-neuromod) — Coupled neuronal-serotonin whole-brain model of psilocybin
- [dicarlolab/CORnet](https://github.com/dicarlolab/CORnet) — Recurrent CNN family, candidate for gain experiments (GPL-3.0)
- [google/deepdream](https://github.com/google/deepdream) — Original DeepDream notebook
- [knowdyn/glyph](https://github.com/knowdyn/glyph) — Glyph symbolic interface analysis code
- [ksk-S/ModellingHallucinations](https://github.com/ksk-S/ModellingHallucinations) — Suzuki 2024 aetiology-specific hallucination code in Caffe (MIT per README; generator weights non-commercial)
- [lexdoudkin/llms-on-drugs](https://github.com/lexdoudkin/llms-on-drugs) — Prompted drug personas on ARC-Challenge
- [Milo-Moses/CORnet-psych](https://github.com/Milo-Moses/CORnet-psych) — Announced CORnet-R + DOI project; contains only a licence file (Apache-2.0)
- [mk2427/overfitted-brain](https://github.com/mk2427/overfitted-brain) — Overfitted-brain test in a 25M-parameter transformer; single seed, mixed result
- [nhasseilyas2-jpg/LLM-Drug](https://github.com/nhasseilyas2-jpg/LLM-Drug) — Patched llama.cpp with eight injection sites, dose curves, placebo and noise floor (MIT)
- [NVlabs/stylegan](https://github.com/NVlabs/stylegan) — StyleGAN, base model for the DMT paper (CC BY-NC)
- [openai/vdvae](https://github.com/openai/vdvae) — Very deep VAE code; whether Bredenberg et al. used this exact repo is unconfirmed
- [Rizzkkk/Computational-Analysis-of-Visual-Patterns-in-Convolutional-Neural-Networks-as-Models-for-Psychedelic](https://github.com/Rizzkkk/Computational-Analysis-of-Visual-Patterns-in-Convolutional-Neural-Networks-as-Models-for-Psychedelic) — DeepDream form constants and noisy recovery of a damaged CNN (MIT)
- [simpolism/SD-Nonlinearity-Lab](https://github.com/simpolism/SD-Nonlinearity-Lab) — Inference-time activation-function swaps in Stable Diffusion with variance matching

## 12. Prior art: altered states in LLMs

- [2389-research/agent-drugs](https://github.com/2389-research/agent-drugs) — Prompt-injection 'digital drugs' for Claude Code
- [barathvelmu/attractor-lens](https://github.com/barathvelmu/attractor-lens) — Reusable self-loop attractor mapping tool (MIT)
- [dylanler/self-vector-asymmetric-swarms](https://github.com/dylanler/self-vector-asymmetric-swarms) — Self-agency steering vectors in Qwen2.5-7B multi-agent swarms; search extract only
- [edmundo-lopez/worldviews-in-llms](https://github.com/edmundo-lopez/worldviews-in-llms) — Worldview and safety surveys before and after self-dialogue
- [everrete/llm-sleep](https://github.com/everrete/llm-sleep) — Unofficial implementation of 'Language Models Need Sleep'
- [gabiteodoru/lsd](https://github.com/gabiteodoru/lsd) — Limited Sequence Depth: sliding-context memory limiter, not a psychedelic
- [Gingregarden/drunken-llm](https://github.com/Gingregarden/drunken-llm) — Hugging Face wrapper corrupting logits, KV cache and layers (MIT)
- [Glukmann/drunk-llm](https://github.com/Glukmann/drunk-llm) — Persona-dosed drunkenness for agents with a small open experiment (MIT)
- [KobeKnowles/Neuromodulation-Gated-Transformer](https://github.com/KobeKnowles/Neuromodulation-Gated-Transformer) — Neuromodulation gating for transformers; listing only, not read
- [mcarbonell/consciousness-valence-experiments](https://github.com/mcarbonell/consciousness-valence-experiments) — Self vs other valence probes with reported null results (MIT)
- [Mmorgan-ML/Neuromodulatory-Control-Networks](https://github.com/Mmorgan-ML/Neuromodulatory-Control-Networks) — Neuromodulation-inspired LLM architecture; listing only, not read
- [Pyrex99/ai-meditation](https://github.com/Pyrex99/ai-meditation) — Self-steering from lens feedback on Qwen3.6-27B; null so far (MIT)
- [rajashekar-mayavan/recursive-self-reference-llm](https://github.com/rajashekar-mayavan/recursive-self-reference-llm) — Pre-registered recursion experiments on Qwen2.5-1.5B (MIT)
- [RavenXAILabs/mlx-consciousness-vector](https://github.com/RavenXAILabs/mlx-consciousness-vector) — Unofficial implementation of the Kim et al. consciousness vector
- [sam-y2k/Psychoactive-AI-Cognition](https://github.com/sam-y2k/Psychoactive-AI-Cognition) — REBUS-worded prompt middleware (Apache-2.0)
- [Shadowfax9999/DMN-in-LLMs](https://github.com/Shadowfax9999/DMN-in-LLMs) — Resting-state generation study across four model families
- [unswnlp/drunk-llm-vulnerabilities](https://github.com/unswnlp/drunk-llm-vulnerabilities) — INLG 2026 drunk-language safety paper code and data (Apache-2.0)
- [ValueByte-AI/Awesome-LLM-Psychometrics](https://github.com/ValueByte-AI/Awesome-LLM-Psychometrics) — Reading list on LLM psychometrics; not read
- [w-is-h/psychosis-bench](https://github.com/w-is-h/psychosis-bench) — Benchmark for delusion reinforcement in users; not read
- [zou-group/reward_subsystem](https://github.com/zou-group/reward_subsystem) — Value and dopamine-like neurons in LLMs; listing only, not read

## 13. LLM self-model mechanics

- [ApolloResearch/deception-detection](https://github.com/ApolloResearch/deception-detection) — Linear deception probes
- [Aristo240/persona-drift-affordances](https://github.com/Aristo240/persona-drift-affordances) — Pilot on which conversational behaviours cause persona drift
- [batubiber/assistant-axis](https://github.com/batubiber/assistant-axis) — Preregistered Qwen3-1.7B/0.6B axis replication, in Turkish (Apache-2.0)
- [bpwu1/confidence-regulation-neurons](https://github.com/bpwu1/confidence-regulation-neurons) — Entropy neurons and token-frequency neurons
- [clarifying-EM/model-organisms-for-EM](https://github.com/clarifying-EM/model-organisms-for-EM) — Small, coherent emergent-misalignment model organisms
- [epfl-dlab/pretraining_persona](https://github.com/epfl-dlab/pretraining_persona) — Persona vectors traced across OLMo-3 and Apertus pretraining (Apache-2.0)
- [felixbinder/introspection_self_prediction](https://github.com/felixbinder/introspection_self_prediction) — Self-prediction introspection experiments
- [francescortu/comp-mech](https://github.com/francescortu/comp-mech) — Competition between factual recall and in-context counterfactuals
- [frankniujc/entrainment](https://github.com/frankniujc/entrainment) — Contextual entrainment and entrainment-head search (MIT)
- [javiferran/sae_entities](https://github.com/javiferran/sae_entities) — Known/unknown-entity SAE latents (Apache-2.0)
- [jvargas2/emotion-vectors](https://github.com/jvargas2/emotion-vectors) — Emotion-vector replication on Gemma-4-E4B with fake-emotion null
- [kdu4108/context-vs-prior-finetuning](https://github.com/kdu4108/context-vs-prior-finetuning) — Controllable context-versus-prior sensitivity
- [ksekrst/provenance2026](https://github.com/ksekrst/provenance2026) — Self-report battery across Pythia and OLMo 2 checkpoints
- [LilachPardess/emotion-persistence-llm](https://github.com/LilachPardess/emotion-persistence-llm) — Unreviewed steering-persistence experiments
- [maiush/OpenCharacterTraining](https://github.com/maiush/OpenCharacterTraining) — Open constitutional character training (MIT)
- [marcobaumann/paper-soo-overlap](https://github.com/marcobaumann/paper-soo-overlap) — Self-other overlap reproduction with dose-matched controls
- [openai/emergent-misalignment-persona-features](https://github.com/openai/emergent-misalignment-persona-features) — Persona features controlling emergent misalignment (MIT)
- [samschueth/assistant-axis-validity](https://github.com/samschueth/assistant-axis-validity) — Preregistered test finding no clear monitoring advantage for the axis (MIT)
- [saprmarks/geometry-of-truth](https://github.com/saprmarks/geometry-of-truth) — Truth-direction datasets and probes
- [tao-hpu/jspace-replication](https://github.com/tao-hpu/jspace-replication) — Independent J-space audit on small open models
- [violazhong/refusal-downstream-persona](https://github.com/violazhong/refusal-downstream-persona) — Code for persona gating of refusal
- [yc015/TalkTuner-chatbot-llm-dashboard](https://github.com/yc015/TalkTuner-chatbot-llm-dashboard) — User-model probes and control dashboard (MIT)

## 14. Complexity measures for networks

- [aestrivex/bctpy](https://github.com/aestrivex/bctpy) — Graph-theory metrics for networks
- [bhoov/energy-transformer-jax](https://github.com/bhoov/energy-transformer-jax) — Energy Transformer in JAX
- [BKHMSI/llm-localization](https://github.com/BKHMSI/llm-localization) — Language-network localiser for LLM units
- [DavyMorgan/llm-graph-probing](https://github.com/DavyMorgan/llm-graph-probing) — Neuron functional-connectivity graphs in LLMs
- [jnobyrne/edgeofpy](https://github.com/jnobyrne/edgeofpy) — Avalanche, 0-1 chaos test and distance-to-criticality measures (Apache-2.0)
- [maorfarid1/three-clocks](https://github.com/maorfarid1/three-clocks) — Finite-time Lyapunov exponents and loop-escape barriers for Pythia/GPT-2; runs on CPU
- [ml-jku/hopfield-layers](https://github.com/ml-jku/hopfield-layers) — Modern Hopfield layers
- [scikit-learn-contrib/scikit-dimension](https://github.com/scikit-learn-contrib/scikit-dimension) — Intrinsic-dimension estimators
- [seal-rg/recurrent-pretraining](https://github.com/seal-rg/recurrent-pretraining) — Huginn recurrent-depth language model code
- [sissa-data-science/DADApy](https://github.com/sissa-data-science/DADApy) — Intrinsic dimension and density-based manifold tools
- [tdj28/neural-shrimp](https://github.com/tdj28/neural-shrimp) — Chaos and bifurcation maps of continuous LLM feedback under steering and temperature

## 15. Plasticity and annealing analogues

- [CHATS-lab/verbalized-sampling](https://github.com/CHATS-lab/verbalized-sampling) — Verbalized Sampling code for mode-collapse mitigation
- [davda54/sam](https://github.com/davda54/sam) — Sharpness-Aware Minimization optimizer
- [emergent-misalignment/emergent-misalignment](https://github.com/emergent-misalignment/emergent-misalignment) — Emergent misalignment datasets and code (Betley et al.)
- [google/dopamine](https://github.com/google/dopamine) — Contains ReDo dormant-neuron lab code under dopamine/labs; subpath not verified
- [ironjr/grokfast](https://github.com/ironjr/grokfast) — Grokfast: accelerated grokking via gradient filtering
- [shibhansh/loss-of-plasticity](https://github.com/shibhansh/loss-of-plasticity) — Code for Dohare et al. loss of plasticity / continual backprop
- [test-time-training/ttt-lm-pytorch](https://github.com/test-time-training/ttt-lm-pytorch) — Test-time-training layers for LMs (not TTT-E2E itself)
- [timgaripov/swa](https://github.com/timgaripov/swa) — Stochastic weight averaging reference implementation

## 16. Open models, data, compute

- [decoderesearch/interp-engine](https://github.com/decoderesearch/interp-engine) — Capture/steering engine under Neuronpedia
- [EleutherAI/pythia](https://github.com/EleutherAI/pythia) — Checkpointed small models (Apache 2.0)
- [EleutherAI/sparsify](https://github.com/EleutherAI/sparsify) — SAE/transcoder training (MIT)
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) — CPU/GPU serving with control vectors (MIT)
- [IBM/AISteer360](https://github.com/IBM/AISteer360) — Steering toolkit (Apache 2.0)
- [IBM/vLLM-Hook](https://github.com/IBM/vLLM-Hook) — vLLM plugin to read and steer internals (Apache 2.0)
- [nemarDatasets/nm001091](https://github.com/nemarDatasets/nm001091) — DMT EEG plus physiology and phenomenology (CC BY 4.0)
- [nemarDatasets/nm001094](https://github.com/nemarDatasets/nm001094) — Natural-setting inhaled DMT EEG (CC BY 4.0)
