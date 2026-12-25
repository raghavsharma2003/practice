# Prior art: psychedelics modelled in artificial neural networks and computational models (non-LLM)

*Compiled 2026-12-25. This report defines what is **not** novel. LLM work is covered only where it sets the frontier; reports 02, 08 and 09 go deeper on it.*

**How to read the evidence tags**

- **[S]**: taken from a search-engine extract of the cited page. Direct fetches of PMC, eLife and Nature were blocked in this session, so I did **not** read those papers in full.
- **[C]**: I cloned or read the repository myself (code, README or docs).
- **[UNVERIFIED]**: not confirmed this session.
- Repositories were checked with `git ls-remote` on 2026-12-25.
- Web search ran out near the end, so two planned follow-ups were not run: details of the cognitive-flexibility VR studies, and a last sweep for self-supervised or apical-dendrite psychedelic models.

## TL;DR

- **"Neural networks as a model of psychedelics" is about ten years old.** The main line runs from DeepDream (2015) to the Hallucination Machine (2017), StyleGAN-DMT (2020), aetiology-specific DeepDream variants (2024) and the oneirogen Wake-Sleep model (eLife, 2024-2026). Nearly all of it is visual. Perturbing trained networks to produce hallucination-like output is older still (Thaler, 1990s; see section 1, not verified online).
- **The strongest prior art is Bredenberg et al.** It trains a network, applies a graded "dose" that shifts activity from bottom-up to top-down control, tests alternative mechanisms, and derives neural predictions. It has code. Any "dose a trained network" claim must be positioned against it.
- **Its sign conflicts with REBUS.** Oneirogen says top-down influence goes *up*. REBUS says prior precision goes *down*. No study found tests both in the same trained network.
- **Whole-brain models are mature but do no cognition.** They have 5-HT2A maps, gain and conductance parameters, and fits to human fMRI. They have no task, language, beliefs or self-model.
- **One result transfers directly.** In a 2026 conductance model, spontaneous complexity rises while the perturbational complexity index (PCI) does not. "Entropy went up" is therefore a weak endpoint alone.
- **"Dosing an LLM's internals" is already done, mostly informally.** UK AISI gave Qwen3 models `lsd` and `ego_death` steering vectors. `LLM-Drug` offers a "hallucinogen" with dose curves, placebo and a noise floor. `psychedelicLLM` injects mid-layer noise. Skipper et al. (2024) reduced attention in CLIP and FLAVA. The closest LLM prior art is `neuromod-llm-poc` ("Digital Psychopharmacology"), with LSD, psilocybin and DMT "packs" on Llama-3.1-8B, a placebo arm, a random-vector control and a questionnaire endpoint [C] (added at fact-check).
- **What those lack:** a receptor-like mechanism, an independently registered and non-circular psychedelic signature (`neuromod-llm-poc` declares its own pre-registration, but its steering sentences paraphrase its questionnaire items), comparison with matched-impairment controls on that signature, and any test of lasting change after washout.
- **Two hobby-scale negative results are useful.** Weight noise during recovery from damage *worsened* a small CNN (90.8% → 10.5%). A frozen Stable Diffusion model with "psychedelic" gain produced texture, not organised geometry.
- **Correction to a claim circulating in this project:** the falling "entropy" in `psychedelicLLM` is *not* output entropy. The code computes a softmax over hidden-state units, and sampling temperature rises with dose as a confound [C].
- **The open frontier:** a receptor-inspired, state-dependent perturbation of a trained language model, tested against matched controls on a multi-part signature, with acute, washout and persistence phases.

## Findings

### 1. DeepDream and feature visualisation

**Origin.** DeepDream runs gradient ascent on the input image to amplify whatever a chosen layer already detects ([google/deepdream](https://github.com/google/deepdream)). The weights never change. What changes is the image, so this is a perturbation of *input under a fixed model*, not of the model.

**Earlier, unlabelled precursor (added at fact-check; from the checker's background knowledge, not verified online).** S. Thaler's "virtual input phenomena" work (*Neural Networks*, 1995, "death of a simple pattern associator") and the later "Creativity Machine" perturb the weights of a trained network and study the confabulated outputs. Check it before claiming that weight or activation noise as a source of hallucination is new.

**Hallucination Machine** (Suzuki, Roseboom, Schwartzman & Seth, 2017, *Scientific Reports*, https://www.nature.com/articles/s41598-017-16316-2) [S]
- *Perturbed:* each frame of a panoramic video, using a modified DeepDream, shown in VR.
- *Measured:* altered-states questionnaire ratings (Experiment 1, reported n=12) against control video and published psilocybin data; temporal production at 1, 2 and 4 s (Experiment 2, n=22).
- *Matched:* several perceptual items differed from control video. The authors call the phenomenology qualitatively similar to classical psychedelics.
- *Did not match:* no time distortion, with evidence for the null (BF10 < 1/3). The intensity item differed most from psilocybin.
- *Lesson:* altered visual content alone does not reproduce the wider state.

**DeepDream as a stimulus for real brains** [S]
- Greco et al. (2021, *Entropy*, https://mdpi.com/1099-4300/23/7/839): 20 volunteers watched original and DeepDream video during EEG. DeepDream raised frontal entropy and gamma-band global connectivity, but *lowered* complexity at several time scales.
- Brizzi et al. (2025, *Dialogues in Clinical Neuroscience*, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12107671/): 50 participants, two 10-minute VR videos. Better cognitive flexibility and inhibitory control after the hallucinatory version. A co-author cautions that neurobiological similarity to drugs is unproven.
- An earlier study reports the same direction for flexibility (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8901713/).
- These show that network-generated images affect people. They do not show that the network is in a psychedelic-like state.

**Aetiology-specific hallucinations** (Suzuki, Seth & Schwartzman, 2024, *Frontiers in Human Neuroscience*, https://www.frontiersin.org/articles/10.3389/fnhum.2023.1159821/full) [S, C]
- *Model:* a CaffeNet classifier coupled to a deep generator network ([code](https://github.com/ksk-S/ModellingHallucinations)).
- *Three knobs* [C]: target layer (`fc8`, `conv3-5`); error function (`winner`, `l2norm`, `fixed`); and whether the generator is used. A blurred input simulates visual loss.
- *Settings per condition* [C]:

| Simulated state | Layer | Generator | Error function | Input |
|---|---|---|---|---|
| Veridical perception | fc8 | yes | winner-take-all | original |
| Complex neurological (Parkinson's, Lewy body) | fc8 | yes | fixed category | original |
| Complex Charles Bonnet | fc8 | yes | fixed category | blurred |
| Simple Charles Bonnet | conv3/4 | yes | fixed category | blurred |
| Complex psychedelic | fc8 | **no** | **l2norm (DeepDream)** | original |
| Simple psychedelic | conv3/4 | **no** | l2norm | original |

- *Human data:* an online survey of recent psychedelic users, and interviews with patients. Groups differed on veridicality, spontaneity and complexity. Participants judged the matching synthetic images representative.
- *Limits:* sample sizes [UNVERIFIED]. The settings were chosen to match phenomenology, so this is descriptive ("computational neurophenomenology"), not a mechanism test.
- *Importance:* it is the best existing template for **discriminating** psychedelic from non-psychedelic alterations. LLM work has no equivalent.

**Undergraduate thesis repo (2026)** [C] ([code](https://github.com/Rizzkkk/Computational-Analysis-of-Visual-Patterns-in-Convolutional-Neural-Networks-as-Models-for-Psychedelic)). It compares DeepDream images with 20 Klüver-type reference patterns. It also damages a small CNN (30% of weights zeroed) and retrains it with weight noise. Final accuracy: control 90.76%, σ=0.01 68.61%, σ=0.05 10.47%. The author reports this honestly as contradicting the entropic-brain-inspired hypothesis. Noise was injected throughout training with no annealing or washout, so it does not test a transient dose.

### 2. Generative models: GANs, style transfer and diffusion

**StyleGAN as DMT** (Schartner & Timmermann, 2020, *Neuroscience of Consciousness*, https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7734438/) [S]
- *Perturbed:* the per-layer noise inputs of NVIDIA's StyleGAN. Removing noise gives smoother, "cleaned-up" faces. Strong noise in early layers gives severe distortion. A style-transfer network illustrates "entities".
- *Measured:* nothing quantitative that I found. Correspondence is by visual resemblance to reports.
- *Limits:* the authors call the interpretations speculative examples. I found no paper-specific code; the base model is [NVlabs/stylegan](https://github.com/NVlabs/stylegan).
- *Note:* removing noise and adding noise were *both* read as DMT-like. With no quantitative criterion, the analogy is hard to falsify.

**Diffusion models**
- Searches found no peer-reviewed paper that uses a diffusion model as a model of psychedelic perception. "Hallucination" in the diffusion literature means sampling artefacts.
- Mustafa (2026, Zenodo preprint, https://doi.org/10.5281/zenodo.24592604; [code](https://github.com/stafawashere/psychedelic-vision-study)) [C] is the closest. A frozen Stable Diffusion 1.5 gets a "dose" that changes photo weighting, caption guidance, frame feedback, denoising strength and gain in the first U-Net down block.
  - The scene returned after the dose in 3 of 3 seeds.
  - The peak missed its geometry, symmetry and motion targets: mean repetition 1.80 against a target above 5.
  - Limits: one scene, three seeds, single author. It is still the only come-up/peak/return design I found in a generative network.
- [SD-Nonlinearity-Lab](https://github.com/simpolism/SD-Nonlinearity-Lab) [C] swaps or flattens U-Net activation functions at inference, with variance matching. It is an art tool with no human comparison. The variance-matching idea is worth copying.

### 3. Wake-Sleep, dreaming and the oneirogen hypothesis

**Bredenberg, Normandin, Richards & Lajoie** (*eLife* 105968, https://elifesciences.org/articles/105968; [code](https://github.com/colinbredenberg/oneirogen-hypothesis), MIT) [S, C]
- *Idea:* 5-HT2A receptors sit on apical dendrites, which carry top-down input. Psychedelics therefore push waking activity partly toward the generative "Sleep" mode.
- *Model:* multicompartment networks trained with Wake-Sleep on MNIST and CIFAR10, plus a recurrent version. The published version adds pretrained very deep VAEs on Tiny ImageNet and FFHQ-256.
- *Code coverage* [C]: the public repository (last commit 2024-09-11) has MNIST, CIFAR10 and recurrent-layer code. I found no VDVAE, Tiny ImageNet VAE or FFHQ experiment in it.
- *Perturbed:* α, the balance of bottom-up and top-down input. In `interp` mode the mix is a log-sum-exp (soft maximum, τ=0.35) of bottom-up and top-down means and variances, not a linear blend. The code [C] also implements two rival modes: `noise` (extra variance) and `excitability` (a gain on mean bottom-up drive). It includes apical-lesion and no-learning controls [C]; the paper's single-compartment control is reported [S] but I did not find it in the public code. Check the sign of `mixing_constant` before reuse: in the layer code, 1 means fully bottom-up.
- *Measured:* apical and basal plasticity, stimulus-conditioned and across-stimulus variability, classifier accuracy, correlation structure and variance spectra.
- *Found* [S]: structured, not random, deformation of the stimulus. In the deep VAE, higher α gave textures and geometric shapes on Tiny ImageNet and bizarre facial changes on FFHQ. Plasticity rose, and not simply through a larger effective learning rate.
- *Limits:* reviewers doubted specificity to 5-HT2A drugs. The assessment calls increased plasticity necessary but not sufficient evidence, since many models predict it. There is no quantitative match to human reports that I found.

**Dream models without psychedelics** [S]
- Deperrois et al. (2022, *eLife*, https://elifesciences.org/articles/76384): adversarial (REM-like) dreaming improves linear separability of representations; perturbed replay (NREM-like) improves robustness.
- Hoel (2021, *Patterns*, https://pmc.ncbi.nlm.nih.gov/articles/PMC8134940; https://arxiv.org/abs/2007.09560): the overfitted brain hypothesis. Dreams act like noise or augmentation that prevents overfitting. This is a hypothesis paper with no new experiment.
- [mk2427/overfitted-brain](https://github.com/mk2427/overfitted-brain) [C] tests it in a 25M-parameter transformer. On one composite task noisy dreaming reached 5.0% against 4.2% for verified dreaming. On the other it reached 24.2% against 44.5%. One seed, preliminary. The prediction that noise itself helps is at best unsupported here.

### 4. Bayesian and predictive-coding accounts: "strong" versus "weak" priors

| Account | Claimed change | Evidence type | Source |
|---|---|---|---|
| Strong priors (Powers, Mathys & Corlett 2017) | Hallucination from *over*weighted perceptual priors | Conditioned hallucinations plus computational fit; voice-hearers more susceptible. **Not a psychedelic study** | https://pubmed.ncbi.nlm.nih.gov/28798131/ |
| REBUS (Carhart-Harris & Friston 2019) | Psychedelics *reduce* precision of high-level priors | Theory | https://doi.org/10.1124/pr.118.017160 |
| Rajpal et al. 2022 (*NeuroImage*) | Drug = lower prior precision; schizophrenia = higher sensory precision | Simulation reproducing M/EEG signal diversity and transfer entropy under LSD, ketamine and schizophrenia | https://pmc.ncbi.nlm.nih.gov/articles/PMC7614773 |
| Synthetic surprise (De Filippo & Schmitz 2024) | Larger prediction-error *signal*, not its precision | Theory | https://pmc.ncbi.nlm.nih.gov/articles/PMC10839673 |
| ALBUS/SEBUS (Safron et al. 2025) | Beliefs strengthen *or* relax, perhaps by dose | Theory | https://academic.oup.com/nc/article/2025/1/niae038/8011394 |
| Oneirogen | *More* top-down generative influence | Trained-network simulation | above |

- The conflict between strong and weak priors is partly about **level**. Weak high-level priors can coexist with strong low- or mid-level ones, which is also how a hallucination with clear content could arise under REBUS. This reconciliation is mine and is untested.
- Pink-Hashkes et al. (2017, https://escholarship.org/uc/item/1j71c2hn) propose a third option: predictions become over-*decomposed*, meaning too detailed and individually improbable [S].
- Alamia et al. (2020, *eLife*, https://elifesciences.org/articles/59784): DMT reduced backward and increased forward travelling waves in EEG, as REBUS predicts. Reviewers called the predictive-coding reading a stretch [S].
- **Active inference:** I found verbal models of ego dissolution (https://academic.oup.com/nc/article/2021/2/niab024/6360857; https://philosophymindscience.org/index.php/phimisci/article/download/8955/8734). I found **no** published POMDP-style agent simulation of psychedelics.
- **In progress:** Milica Kiš (Comenius University) lists doctoral work on psychedelic visual hallucinations from precision changes in a hierarchical predictive-coding model (https://dai.fmph.uniba.sk/w/Doctoral_Colloquia/en). No paper found. Watch for this.

### 5. Neural fields and geometric hallucinations

- Ermentrout and Cowan, then Bressloff, Cowan et al. (2001, https://www.math.utah.edu/~bresslof/publications/01-1.pdf), explain tunnels, spirals, lattices and cobwebs as pattern-forming instabilities of V1 seen through the retina-to-cortex map [S].
- *Perturbed:* a gain-like excitability parameter that destabilises the uniform resting state. *Matched:* the classic form constants.
- Recent work adds external stimulation such as flicker (Tamekue et al., https://arxiv.org/abs/2207.03901; a review of the field, https://pmc.ncbi.nlm.nih.gov/articles/PMC12342384/).
- A 2026 computer-vision mapping of flicker-induced hallucinations finds current neural-field models cover only a limited subset of observed patterns (https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0343853) [S].
- *Why it matters:* this is the best case of deriving psychedelic *content* from *architecture plus instability*. The equivalent question for a transformer is which patterns its own symmetries favour when gain rises.

### 6. Attractor, Boltzmann and energy-landscape models

- **Hopfield, for psychosis:** Hoffman (1987) overloaded a Hopfield network and compared the resulting "parasitic" states to hallucinations and delusions (review: https://arxiv.org/abs/1906.10015). Loh, Rolls & Deco (2007, https://ideas.repec.org/a/plo/pcbi00/0030228.html) reduced NMDA and GABA conductance and destabilised attractors [S]. I found no Hopfield study labelled as psychedelic.
- **Deep Boltzmann machine:** Reichert, Series & Storkey (2010 NeurIPS; 2013 *PLoS Comput Biol*, https://pmc.ncbi.nlm.nih.gov/articles/PMC3715531). Remove input, let homeostasis restore activity, and the network hallucinates learned content. This models Charles Bonnet syndrome [S]. It is the cleanest prior art for *homeostatic compensation* as a cause of hallucination.
- **Serotonin and working memory:** network models show 5-HT acting through 5-HT1A and 5-HT2A changes spatial working memory along an inverted U (https://academic.oup.com/cercor/article/24/9/2449/317803; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3783948/) [S]. Dose-response need not be monotonic.
- **Dual-receptor "energy-based model"** (Juliani et al. 2024, https://www.biorxiv.org/content/10.1101/2024.04.12.589282v1; [code](https://github.com/awjuliani/serotonin-ebm), MIT) [S, C].
  - 5-HT2A adds random perturbation to an energy landscape; 5-HT1A smooths it. Mixed agonists give the best simulated therapeutic result with better tolerability.
  - The code shows a randomly generated **2-D landscape** (50×50 by default) with gradient steps, homeostatic and Hebbian terms, and warm-up, drug and cool-down phases (50/200/150 steps). It is **not a trained network** and represents no content.
  - The warm-up/drug/cool-down design is directly reusable.
- **Control energy:** Singleton et al. (2022, *Nat Commun*, https://www.nature.com/articles/s41467-022-33578-1). LSD and psilocybin lower the energy needed to move between fMRI states. The 5-HT2A map lowers it more than other receptor maps tested. A preprint version notes that this receptor-specific result was computed on placebo data [S].
- **Ising temperature:** Ruffini et al. (2023, *PLoS Comput Biol*, https://pmc.ncbi.nlm.nih.gov/articles/PMC9943020). Fitted temperature was higher under LSD (n=15, p=9×10⁻⁵). Placebo was already above the critical point, so LSD moved the brain *further from* criticality [S].
- **Neural annealing** (Johnson and Gómez-Emilsson, QRI, https://www.lesswrong.com/posts/zcYJBTGYtcftxefz9/) is a metaphor of heating, then cooling, brain dynamics. No empirical validation found.
- **Neural geometrodynamics** (Ruffini et al. 2024, *Entropy*, https://www.mdpi.com/1099-4300/26/1/90) unifies fast dynamics, plasticity and metaplasticity on separate timescales. Conceptual.
- **Deep CANALs** (Juliani, Safron & Kanai 2024, https://pmc.ncbi.nlm.nih.gov/articles/PMC10965250) is the main paper bringing deep-learning ideas (overfitting, plasticity loss) *into* psychedelic theory. It separates two kinds of canalisation. It reports no psychedelic network experiment that I could find.

### 7. Whole-brain biophysical models

| Study | Perturbed | Matched or found | Caveat |
|---|---|---|---|
| Deco et al. 2018, *Curr Biol* (https://repositori.upf.edu/items/6733999d-0cfb-49df-9ca3-d33e86170bf6/full) | Neuronal gain scaled by PET 5-HT2A density | LSD fMRI, with and without music | No content |
| Kringelbach et al. 2020, *PNAS* (first author from memory [UNVERIFIED]; https://pmc.ncbi.nlm.nih.gov/articles/PMC7196827; [code](https://github.com/decolab/pnas-neuromod)) | Two-way coupling of neurons and serotonin release | Psilocybin fMRI | Specific fit values [UNVERIFIED] |
| Burt et al. 2021, *eLife* (https://elifesciences.org/articles/69320) | Gain, mainly on pyramidal cells, scaled by *HTR2A* expression | Topography of LSD effects | 5-HT2A distribution is critical |
| Jobst et al. 2021, *NeuroImage* (https://pmc.ncbi.nlm.nih.gov/articles/PMC8063176) | Strong virtual perturbation of Hopf models fitted to LSD | Longer recovery time and more diverse responses under LSD | In silico response only |
| Herzog et al. 2023, *Sci Rep* (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10110594/) | 5-HT2A gain in a mean-field model | Entropy rises everywhere, most in visual areas | Pattern explained by **connectome topology**, not receptor density |
| Vohryzek et al. 2024, *Brain Comms* (https://academic.oup.com/braincomms/article/7608816) | Regional changes to Hopf models of depressed patients | Regions predicting response correlate with 5-HT2A and 5-HT1A maps | Commentary questions the clinical mapping |
| Coronel et al., laminar model (*Network Neuroscience*, https://doi.org/10.1162/NETN.a.540; author name [UNVERIFIED]) | Gain on layer 5 pyramidal inputs | Alpha suppression, gamma increase | Neural mass, not spiking |
| Alnagger et al. 2025, *Adv Sci* (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12931207/) | Simulated LSD/psilocybin in patients with disorders of consciousness | Shift toward criticality, larger in minimally conscious patients | Prediction only, no trial |
| **Martin, Cofré & Destexhe 2026**, *Sci Rep* (https://www.nature.com/articles/s41598-026-67805-2; preprint https://www.biorxiv.org/content/10.1101/2025.10.20.683366.full.pdf; journal version not re-verified) | Reduced K⁺ leak conductance, scaled by 5-HT2A density (mean field of spiking AdEx neurons) | **Lempel-Ziv complexity up, alpha down, PCI unchanged** | Best receptor-to-parameter link |

All [S].

- **Added at fact-check, taken from report 08 in this project and not re-checked here.** Piccinini et al. 2025 model DMT with a drug-timed bifurcation parameter, so a time course in a whole-brain model already exists (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11897362/). Ort et al. 2023 give the *human* version of the Martin result: psilocybin raised spontaneous Lempel-Ziv complexity and left TMS-EEG PCI unchanged (N=22, https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373). Use that as the empirical anchor for experiment seed 3.

- **Disagreements to note.** Burt et al. say the receptor map is critical. Herzog et al. say topology explains the entropy pattern. Ruffini et al. put LSD further *from* criticality, whereas Alnagger et al. describe psychedelics as nearer to it.
- Two GitHub-only projects add little evidence. `ego-dissolution-dmf` [C] finds a 5-HT2A-only condition gives +5.4% complexity but −46% integration once firing rates are matched. That **rate-matching control** is worth copying. `dmt-fmri-kuramoto-simulation` [C] is a student project.

### 8. Reinforcement learning, exploration and plasticity

- **Human anchor:** LSD raised the reward learning rate most and lowered stimulus stickiness, read as more exploration (https://www.cambridge.org/core/journals/psychological-medicine/article/effect-of-lysergic-acid-diethylamide-lsd-on-reinforcement-learning-in-humans/28E41FEE97D3A8614C77DC54DF501489) [S].
- **Artificial agents:** I found **no** deep-RL agent given a psychedelic manipulation. The nearest work removes connections from a deep-RL agent to imitate spine loss in depression, and lists psychedelics as a keyword (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11576168/) [S].
- **Critical periods:** ANNs show critical periods without declining biological plasticity, possibly because of learning-rate annealing (ICLR 2024, https://proceedings.iclr.cc/paper_files/paper/2024/file/f358b2a880adf34939d2d6f926e54d2a-Paper-Conference.pdf) [S]. I found no one modelling psychedelic reopening of critical periods as restored plasticity in an ANN.

### 9. Recurrent, reservoir and recurrent-CNN models

- I found **no** published task-trained RNN with a 5-HT2A-like gain, and **no** psychedelic reservoir-computing study. Bredenberg's recurrent variant is trained for representation, not on cognitive tasks.
- [Milo-Moses/CORnet-psych](https://github.com/Milo-Moses/CORnet-psych) (July 2026) is titled "Giving the CORnet-R neural network the DOI psychedelic". The public repo holds **only a licence file** [C]. Someone intends this experiment. Do not cite it as a result.
- Deep learning is also used to *analyse* drugged brains, for example TAVRNN on psilocybin data (https://www.biorxiv.org/content/10.1101/2025.03.09.642197v3.full), BrainSymphony (https://arxiv.org/abs/2506.18314), and transformers trained on experience reports with activation patching (https://www.researchsquare.com/article/rs-12023288/v1) [S]. These model data about psychedelics. They do not put a network into a psychedelic state.

### 10. The boundary with language models

| Work | Perturbation | Internal? | Main limitation |
|---|---|---|---|
| Skipper, Kuc, Cooper & Timmermann 2024 (https://arxiv.org/abs/2410.00257) [S] | Reduced attention to language/vision in CLIP and FLAVA | Yes | Outcome is embedding similarity to questionnaire text |
| **[neuromod-llm-poc](https://github.com/cneckar/neuromod-llm-poc)**, "Digital Psychopharmacology" (cneckar, 2025-26, MIT) [C] | LSD, psilocybin, DMT, mescaline and 2C-B "packs" on Llama-3.1-8B-Instruct: temperature, steering vectors and head masking in the LSD pack; 13 packs, 126 trials per condition; also SDXL-Turbo images | Yes, plus sampler | Circular: steering sentences ("The boundary between myself and the object is dissolving") mirror the questionnaire items. Temperature confound. No journal or arXiv record found |
| Black & Bloom 2026, UK AISI (https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3; [code](https://github.com/UKGovernmentBEIS/llm-self-steering)) [S, C] | 40 steering vectors in Qwen3-8B/32B, including `lsd`, `mdma`, `ego_death`, `dissociated` | Yes | Vectors come from *stories about* the states, so they are semantic, not mechanistic |
| [LLM-Drug](https://github.com/nhasseilyas2-jpg/LLM-Drug) (Oct 2026) [C] | "Hallucinogen" = residual noise in the middle 70% of layers, logit noise and boosted random tokens. 12 other techniques | Yes | Measures impairment, not altered-state structure. 30 test items; internal noise is bundled with logit noise and token boosting |
| [psychedelicLLM](https://github.com/l0d0v1c/psychedelicLLM) (Dec 2025) [C] | Mid-layer noise and rotation in a 3B model | Yes | See below |
| Lee et al. 2025 (https://arxiv.org/abs/2504.08016) [S] | SAE-derived steering for *psychopathology* | Yes | Not psychedelic; close method template |
| [sleeping-llm](https://github.com/epilefelipe/sleeping-llm) (Dec 2026) [C] | "Coma" lesions with a PCI-like measure | Yes | The authors retract the PCI-collapse claim: corrected PCI rises under damping in several setups, but their report says the direction depends on model and protocol (it falls in Qwen2.5-1.5B) |
| "Can LLMs Get High?" 2026 (https://www.researchsquare.com/article/rs-8682370/v1); "LLMs on Drugs" 2025 (https://arxiv.org/abs/2512.18546); Glyph 2025 (https://arxiv.org/abs/2503.23245) [S] | Prompting or a symbolic interface | No | Role-play |
| "Trippin' Transformers", CloudWalk residency 2025 (https://www.cloudwalk.io/ai-residency-selected) [S] | Altered state in an LLM compared with LSD fMRI | Planned | No results found |

**Reading the `psychedelicLLM` code** [C]
- The reported "entropy" (10.35 falling to 9.19 bits) comes from a softmax over **hidden-state units** at five layers. It is not the entropy of the next-token distribution.
- Sampling temperature rises with dose (0.7 + 1.3 × intensity), as does top-p. Internal and sampling effects are therefore confounded.
- Dimension shuffle runs only above intensity 0.4 and "bleed" only above 0.6. The README results stop at 0.3, so **neither was active**.
- Nothing about output entropy or the entropic brain can be concluded from it. Reports 02, 09 and 10 currently describe this figure as output entropy and should be corrected.

In the `neuromod-llm-poc` paper source [C], the LSD pack scores 0.88 against 0.00 for placebo and 0.12 (p=0.15) for a random vector, and only 0.40 on the Instruct model in a separate base-versus-Instruct comparison (base: 1.10). Treat the numbers as unreplicated.

**Relevant to blinding:** Llama, Olmo and Qwen models can detect and localise dropout or Gaussian noise applied to their own activations (https://arxiv.org/abs/2604.17465) [S]. A noise "placebo" is not invisible to the model.

## Established vs contested vs speculative

**Established (as modelling results)**
- Simple instability of V1-like fields reproduces the main form constants.
- Networks that learn generative models can "hallucinate" learned content when top-down drive or homeostasis dominates.
- 5-HT2A-scaled gain or conductance changes in whole-brain models reproduce several LSD and psilocybin imaging signatures.
- DeepDream imagery resembles psychedelic visuals enough to be rated as representative.

**Contested**
- Whether psychedelics weaken or strengthen top-down influence.
- Whether receptor distribution or network topology determines the effect.
- Whether the psychedelic brain moves toward or away from criticality.
- Whether DeepDream says anything about *mechanism*. It amplifies features by gradient ascent, and no such operation is known in cortex.

**Speculative**
- Neural annealing as therapy, StyleGAN noise as a serotonergic analogue, and the overfitted-brain reading of psychedelics.
- Any inference from "output looks trippy" to "the system is in an altered state".

**Recurring weaknesses**
- *Resemblance as evidence.* Opposite manipulations have both been called DMT-like.
- *No specificity controls.* Few studies ask whether an equally disruptive non-psychedelic change gives the same result.
- *Entropy as a universal marker.* Results vary by measure. In Ruffini et al., one complexity measure tracked temperature (r=0.56, p=0.03) and Lempel-Ziv did not (r=0.13, p=0.65).
- *Vision only.* Self, language, meaning, emotion and lasting change are almost unmodelled.

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| Hallucination Machine, time distortion | None; BF10 < 1/3 (n=22) | Suzuki 2017 [S] |
| DeepDream EEG / VR cognition samples | n=20 / n=50 | Greco 2021; Brizzi 2025 [S] |
| Ising temperature, LSD vs placebo | p = 9×10⁻⁵, n=15 | Ruffini 2023 [S] |
| Complexity vs PCI under simulated 5-HT2A | LZc up, PCI unchanged | Martin 2026 [S] |
| Rate-matched 5-HT2A mean-field model | complexity +5.4%, integration −46% | ego-dissolution-dmf, not peer reviewed [C] |
| CNN recovery with weight noise σ = 0 / 0.01 / 0.05 | 90.76% / 68.61% / 10.47% (10 trials each) | Rizzkkk repo [C] |
| Diffusion "dose", peak repetition | mean 1.80, target > 5, 3 seeds | Mustafa 2026 [C] |
| LLM-Drug "hallucinogen", accuracy at 0/50/150/300/500 "mg" | 60/63/43/40/10% (Qwen2.5-0.5B, 30 items, about ±17 points) | repo docs [C] |
| Same, qwen3-coder 30B at 0/150/500 | 100/100/27% (15 items) | repo docs [C] |
| LLM-Drug hallucinogen noise size | residual noise RMS up to 0.12 × token RMS | repo docs [C] |
| AISI redosing, 8B model | about 25% with real vectors vs 4.2% placebo | Black & Bloom 2026 [S] |
| "LLMs on Drugs", accuracy | control 0.45, LSD persona 0.19 (100 items; missing answers 21 vs 53). An earlier run in the repo gave 0.40 vs 0.25 | [repo results](https://github.com/lexdoudkin/llms-on-drugs) [C] |

## Implications for the psychedelic-LLM programme

### Premise corrections

1. **"Nobody has done this" is false.** Networks have been dosed since 2017, and LLM internals since at least 2024-2025. Novelty must come from mechanism, controls and measurement.
2. **"Known neural mechanisms" is too strong.** 5-HT2A agonism is well supported as the trigger. How that becomes altered experience is disputed, including the *sign* of the top-down effect.
3. **"LLMs are neural networks too" licenses less than it seems.** A standard transformer has no apical/basal split, neuromodulators, spontaneous activity or homeostasis. It has no ongoing plasticity at inference, and no recurrence within a forward pass.
4. **Existing models support claims about function, not experience.** None of the prior art shows that a perturbed network has experiences, and the programme should not imply it.

### Mappings, and where they break

| Biological model | LLM analogue | Where it breaks |
|---|---|---|
| Multiplicative gain scaled by receptor density (Deco, Burt) | Scale MLP or feature activations in a chosen subset of units | No receptor map; the subset must be justified. LayerNorm partly cancels global gain |
| Reduced K⁺ leak (Martin) | Lower activation threshold for a unit subset | Transformers have no resting dynamics |
| α shift toward top-down (Bredenberg) | Reweight learned prior against context | "Top-down" has no unique meaning in a feedforward stack |
| Lower prior precision (REBUS) | Flatten late-layer predictions, or raise context weight in knowledge conflicts | Temperature changes sampling only, not belief |
| DeepDream | Maximise features under a fluency constraint ([dreamy](https://github.com/Confirm-Solutions/dreamy), https://arxiv.org/abs/2402.01702) | Text is discrete |
| Drug then washout (Juliani) | Perturb during limited fine-tuning, then remove | Inference-only dosing cannot persist beyond the context |

### Experiment seeds

1. **REBUS against oneirogen in one model.** Use prompts where stored knowledge conflicts with context. Fit the weight given to context as dose rises. REBUS predicts it rises, oneirogen predicts it falls, and ALBUS allows a sign change with dose. First validate the measure on Bredenberg's code, which already has `interp`, `noise` and `excitability` modes.
2. **Specificity at matched impairment.** Match conditions on capability loss (for example equal drop in accuracy or equal rise in perplexity). Compare receptor-like gain with Gaussian noise, random-direction steering, dropout, raised temperature and layer damping. A psychedelic claim needs a distinct *profile*, not just more disruption.
3. **Spontaneous against evoked complexity.** Look for the Martin et al. pattern: complexity of ongoing activity up, response to a probe perturbation unchanged. `sleeping-llm` shows how easily a PCI-like measure goes wrong; use its paired design.
4. **Aetiology battery for language.** Port Suzuki's three dimensions. Veridicality becomes factual grounding, spontaneity becomes dependence on the prompt, and complexity becomes level of representation. Test whether psychedelic-like, psychosis-like and deafferentation-like settings separate.
5. **Come-up, peak, washout, integration.** Combine transient perturbation with a small amount of learning, then test persistence. Prediction: transient gain during learning changes later flexibility more than the same learning without gain. The CNN result above is a warning that noise alone may simply destroy the model.
6. **Transformer "form constants".** Raise gain and catalogue which structured failures recur across prompts, seeds and models. Repetition, language switching and list-like loops are candidates. If they follow from architecture, they are the nearest analogue of Klüver's patterns.
7. **Semantic against mechanistic dosing.** Compare AISI's story-derived `lsd` and `ego_death` vectors with a receptor-like perturbation containing no psychedelic text. Similar internal effects would be surprising and important. If only the semantic vectors produce "trip" language, the effect is role-play.

### Minimum controls learned from prior art

- Match overall activation magnitude (the analogue of rate matching) and variance.
- Keep sampling settings fixed across doses.
- Include placebo *and* a noise-floor arm.
- Fix the target signature before looking at outputs.
- Report several entropy measures and state exactly which distribution each uses.
- Expect non-monotonic dose curves.

## Repos, datasets and tools

All resolved on 2026-12-25. "None found" means I did not find a licence; do not copy code without asking.

| Repo | What it is | Licence |
|---|---|---|
| https://github.com/colinbredenberg/oneirogen-hypothesis | Wake-Sleep psychedelic model (no VDVAE experiments found in it) | MIT |
| https://github.com/ksk-S/ModellingHallucinations | Suzuki 2024; Caffe, old dependencies | MIT per README; generator weights non-commercial |
| https://github.com/google/deepdream | Original DeepDream notebook | Not checked |
| https://github.com/NVlabs/stylegan | StyleGAN used by Schartner & Timmermann | CC BY-NC |
| https://github.com/openai/vdvae | Very deep VAE family used in Bredenberg's later figures (whether they used this repo is [UNVERIFIED]) | Not checked |
| https://github.com/awjuliani/serotonin-ebm | 5-HT1A/2A landscape simulation | MIT |
| https://github.com/decolab/pnas-neuromod | Psilocybin whole-brain model | MIT-style text in `LICENSE.rtf` (© Gustavo Deco) |
| https://github.com/singlesp/energy_landscape | Control-energy analysis for Singleton 2022 | None found |
| https://github.com/netneurolab/hansen_receptors | PET receptor maps, including 5-HT2A | Not checked |
| https://github.com/timmer500/DMT_Imaging | DMT imaging project | Not checked |
| https://github.com/anders-s-olsen/CopBET | Brain-entropy toolbox (MATLAB) | Not checked |
| https://github.com/dicarlolab/CORnet | Recurrent CNN; untouched target for gain experiments | GPL-3.0 |
| https://github.com/Milo-Moses/CORnet-psych | Declared CORnet-R + DOI project; licence file only | Apache-2.0 |
| https://github.com/stafawashere/psychedelic-vision-study | Stable Diffusion dose study | MIT code, CC BY 4.0 text |
| https://github.com/simpolism/SD-Nonlinearity-Lab | Diffusion activation-function swaps | None found |
| https://github.com/Rizzkkk/Computational-Analysis-of-Visual-Patterns-in-Convolutional-Neural-Networks-as-Models-for-Psychedelic | DeepDream form constants, noisy recovery | MIT |
| https://github.com/Biniruprojects/ego-dissolution-dmf | Rate-matched 5-HT2A + N₂O model | MIT |
| https://github.com/albanana321/dmt-fmri-kuramoto-simulation | DMT Kuramoto model | MIT |
| https://github.com/mk2427/overfitted-brain | Overfitted-brain test in a transformer | None found |
| https://github.com/UKGovernmentBEIS/llm-self-steering | 40 "drug" vectors for Qwen3 | None found |
| https://github.com/nhasseilyas2-jpg/LLM-Drug | Patched llama.cpp, eight injection sites, dose curves | MIT |
| https://github.com/freddie-freeloader/machinic-psychopharmacology | Agonist, partial-agonist and gain operators | MIT |
| https://github.com/l0d0v1c/psychedelicLLM | Mid-layer noise in SmolLM3-3B | MIT per README |
| https://github.com/epilefelipe/sleeping-llm | LLM "coma" lesions and PCI-like metric | MIT |
| https://github.com/teddy4445/can_llm_get_high | Prompted trip narratives; input data not included | MIT |
| https://github.com/knowdyn/glyph | Glyph analysis code | Not checked |
| https://github.com/lexdoudkin/llms-on-drugs | Prompted personas on ARC | None found |
| https://github.com/Confirm-Solutions/dreamy | Fluent feature maximisation for LLMs | MIT |
| https://github.com/cneckar/neuromod-llm-poc | LLM "neuromodulation packs" including psychedelics | MIT |

**Data:** LSD fMRI, OpenNeuro ds003059 (https://openneuro.org/datasets/ds003059/versions/1.0.0); Suzuki stimuli (https://osf.io/nr4ke/).

## Open questions / gaps nobody has filled (as of Dec 2026)

These are absences in my searches (about 90 web queries plus GitHub repository search), not proofs. Unindexed theses and very recent preprints may exist.

**Already done, so not claimable as firsts**
- Network-generated psychedelic imagery, and human ratings of it.
- A graded "dose" in a trained network, including alternatives to top-down shift.
- 5-HT2A-scaled gain in whole-brain models.
- Noise injected into LLM layers under a psychedelic label.
- `lsd` and `ego_death` steering vectors, and LLM self-administration.
- LLM dose-response curves with placebo.
- Reduced attention producing "ego-less" embedding similarity.
- Prompted LLM trip reports compared with human ones.
- "Psychedelic" activation-plus-sampler packs in an LLM, scored on a 5D-ASC-derived questionnaire against placebo and random-vector arms (`neuromod-llm-poc`).

**No example found** (items 1-9 were not all re-searched at fact-check; see the verification log)
1. A receptor-inspired, *state-dependent* perturbation (gain or threshold on a principled unit subset) of a trained language model, evaluated against a pre-specified, non-circular psychedelic signature. `neuromod-llm-poc` is the nearest: not receptor-based, not content-free, and its endpoint overlaps its steering text.
2. A psychedelic claim about an LLM that survives matched-impairment controls.
3. A direct REBUS versus oneirogen test in one trained network with known priors.
4. The dissociation of spontaneous and perturbational complexity tested in an LLM under a psychedelic-like change.
5. Persistence after washout. No LLM study tests whether a transient perturbation during learning leaves lasting change.
6. A causal account of how self-related features change under a *non-semantic* perturbation.
7. A task-trained RNN or reservoir with 5-HT2A-like gain. One recurrent-CNN project is announced but empty.
8. A deep-RL agent dosed and tested against the human LSD learning-rate result.
9. A POMDP active-inference simulation of ego dissolution.
10. A quantitative comparison of perturbed-LLM representational change with human LSD brain data. One project announced it; no results found.

**Most defensible novelty statement**

> To our knowledge, no prior study has applied a receptor-inspired, content-free perturbation to a trained language model and shown a pre-specified, non-circular, multi-part psychedelic signature that is distinct from equally impairing controls, and then tested whether any change persists after the perturbation ends.

Each clause is needed. Drop any one and existing work comes close.

## Sources

**Visual and generative models**
- Suzuki et al. 2017: https://www.nature.com/articles/s41598-017-16316-2
- Suzuki, Seth & Schwartzman 2024: https://www.frontiersin.org/articles/10.3389/fnhum.2023.1159821/full
- Greco et al. 2021: https://mdpi.com/1099-4300/23/7/839
- Brizzi et al. 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12107671/
- Simulated hallucinations and flexibility: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8901713/
- Schartner & Timmermann 2020: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7734438/
- Mustafa 2026: https://doi.org/10.5281/zenodo.24592604

**Dreaming and Wake-Sleep**
- Bredenberg et al.: https://elifesciences.org/articles/105968 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC13099140/
- Reviews: https://elifesciences.org/reviewed-preprints/105968v2/reviews
- Secondary summary used for deep-VAE detail: https://mentalhealthdaily.com/2026/05/13/psychedelic-hallucinations-memory-replay-plasticity/
- Deperrois et al. 2022: https://elifesciences.org/articles/76384
- Hoel 2021: https://arxiv.org/abs/2007.09560

**Bayesian and predictive accounts**
- Powers et al. 2017: https://pubmed.ncbi.nlm.nih.gov/28798131/
- REBUS: https://doi.org/10.1124/pr.118.017160
- Rajpal et al. 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC7614773
- De Filippo & Schmitz 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC10839673
- ALBUS 2025: https://academic.oup.com/nc/article/2025/1/niae038/8011394
- Pink-Hashkes et al. 2017: https://escholarship.org/uc/item/1j71c2hn
- Alamia et al. 2020: https://elifesciences.org/articles/59784
- Active inference and ego dissolution: https://academic.oup.com/nc/article/2021/2/niab024/6360857 ; https://philosophymindscience.org/index.php/phimisci/article/download/8955/8734
- Kiš colloquium: https://dai.fmph.uniba.sk/w/Doctoral_Colloquia/en

**Fields, attractors and landscapes**
- Bressloff et al. 2001: https://www.math.utah.edu/~bresslof/publications/01-1.pdf
- Tamekue et al.: https://arxiv.org/abs/2207.03901
- Flicker hallucination review and mapping: https://pmc.ncbi.nlm.nih.gov/articles/PMC12342384/ ; https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0343853
- Schizophrenia network review: https://arxiv.org/abs/1906.10015
- Loh et al. 2007: https://ideas.repec.org/a/plo/pcbi00/0030228.html
- Reichert et al. 2013: https://pmc.ncbi.nlm.nih.gov/articles/PMC3715531
- Serotonin working-memory models: https://academic.oup.com/cercor/article/24/9/2449/317803 ; https://www.ncbi.nlm.nih.gov/pmc/articles/PMC3783948/
- Juliani et al. 2024: https://www.biorxiv.org/content/10.1101/2024.04.12.589282v1
- Singleton et al. 2022: https://www.nature.com/articles/s41467-022-33578-1
- Ruffini et al. 2023, 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC9943020 ; https://www.mdpi.com/1099-4300/26/1/90
- Deep CANALs: https://pmc.ncbi.nlm.nih.gov/articles/PMC10965250
- Neural annealing: https://www.lesswrong.com/posts/zcYJBTGYtcftxefz9/

**Whole-brain models**
- Deco 2018: https://repositori.upf.edu/items/6733999d-0cfb-49df-9ca3-d33e86170bf6/full
- PNAS 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7196827
- Burt 2021: https://elifesciences.org/articles/69320
- Jobst 2021: https://pmc.ncbi.nlm.nih.gov/articles/PMC8063176
- Herzog 2023: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10110594/
- Vohryzek 2024: https://academic.oup.com/braincomms/article/7608816
- Laminar model: https://doi.org/10.1162/NETN.a.540
- Alnagger 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12931207/
- Martin 2026: https://www.nature.com/articles/s41598-026-67805-2

**Learning and plasticity**
- LSD and reinforcement learning: https://www.cambridge.org/core/journals/psychological-medicine/article/effect-of-lysergic-acid-diethylamide-lsd-on-reinforcement-learning-in-humans/28E41FEE97D3A8614C77DC54DF501489
- Synapse loss in deep RL: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11576168/
- Critical periods in networks: https://proceedings.iclr.cc/paper_files/paper/2024/file/f358b2a880adf34939d2d6f926e54d2a-Paper-Conference.pdf

**Networks that analyse psychedelic data**
- TAVRNN: https://www.biorxiv.org/content/10.1101/2025.03.09.642197v3.full
- BrainSymphony: https://arxiv.org/abs/2506.18314
- Receptor-experience transformers: https://www.researchsquare.com/article/rs-12023288/v1

**Language-model boundary**
- https://arxiv.org/abs/2410.00257
- https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3
- https://www.researchsquare.com/article/rs-8682370/v1
- https://arxiv.org/abs/2512.18546
- https://arxiv.org/abs/2503.23245
- https://arxiv.org/abs/2504.08016
- https://arxiv.org/abs/2604.17465
- https://arxiv.org/abs/2402.01702
- https://www.cloudwalk.io/ai-residency-selected
- https://github.com/cneckar/neuromod-llm-poc

## Verification log (independent fact-check)

Checked 2026-12-25. **Limits:** the web-search budget shared across this run was exhausted for most of the check (a few searches got through), and direct fetches of elifesciences.org, nature.com, arxiv.org, lesswrong.com and biorxiv.org were blocked by the session's network rules. Verification therefore rests mainly on reading the cited repositories. Paper-only claims marked "could not verify" keep their original [S] status.

**Links.** All 28 GitHub URLs in the original report answered `git ls-remote`; none removed.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Bredenberg code: MIT, `interp`/`noise`/`excitability` modes, apical lesion, no-learning config, recurrent layers, `mixing_constant`=1 is bottom-up | Confirmed | https://github.com/colinbredenberg/oneirogen-hypothesis |
| 2 | Bredenberg code supports the deep-VAE results and a single-compartment control | Corrected: neither found in the public repo | same |
| 3 | Bredenberg eLife version of record, deep-VAE findings, reviewer assessment | Could not verify (search showed only reviewed-preprint pages) | https://elifesciences.org/reviewed-preprints/105968 |
| 4 | `psychedelicLLM`: softmax over hidden units; temperature 0.7+1.3×intensity; top-p rises; shuffle >0.4 and bleed >0.6 inactive in README examples (max 0.3) | Confirmed | https://github.com/l0d0v1c/psychedelicLLM |
| 5 | Reports 02, 09 and 10 call that figure output entropy | Confirmed by reading them (08 has it right). Those reports were not edited here | `reports/02`, `09`, `10` |
| 6 | Martin, Cofré & Destexhe 2026 in *Sci Rep*: LZc up, PCI unchanged | Could not verify the journal version; report 08 cites a preprint with the same result | https://www.biorxiv.org/content/10.1101/2025.10.20.683366.full.pdf |
| 7 | AISI: 40 vectors on Qwen3-8B/32B, `lsd`, `ego_death`, story-derived, placebo arms | Confirmed | https://github.com/UKGovernmentBEIS/llm-self-steering |
| 8 | AISI redosing about 25% vs 4.2% placebo | Could not verify (post blocked; logs not re-analysed) | https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3 |
| 9 | LLM-Drug: hallucinogen definition, both accuracy curves, ±17 points, RMS 0.12 × token RMS in middle 70%, placebo and noise floor | Confirmed; added that logit noise is bundled in | https://github.com/nhasseilyas2-jpg/LLM-Drug |
| 10 | `sleeping-llm`: corrected PCI rises under damping | Corrected: direction depends on model and protocol | https://github.com/epilefelipe/sleeping-llm (`docs/REPORT_EXP17_23.md`) |
| 11 | Diffusion study: scene returned 3/3, mean repetition 1.80 vs >5, licences | Confirmed | https://github.com/stafawashere/psychedelic-vision-study |
| 12 | CNN recovery accuracies 90.76 / 68.61 / 10.47%, 10 trials, 20 reference patterns | Confirmed | https://github.com/Rizzkkk/Computational-Analysis-of-Visual-Patterns-in-Convolutional-Neural-Networks-as-Models-for-Psychedelic |
| 13 | `ego-dissolution-dmf`: +5.4% complexity, −46% integration, rate-matched | Confirmed (n=6 seeds; ±14 on integration) | https://github.com/Biniruprojects/ego-dissolution-dmf |
| 14 | `overfitted-brain`: 5.0 vs 4.2%, 24.2 vs 44.5%, one seed | Confirmed (first pair has overlapping intervals) | https://github.com/mk2427/overfitted-brain |
| 15 | Juliani: 50×50 landscape, 50/200/150 phases, not a trained network | Confirmed | https://github.com/awjuliani/serotonin-ebm |
| 16 | `CORnet-psych` holds only a licence file | Confirmed | https://github.com/Milo-Moses/CORnet-psych |
| 17 | "LLMs on Drugs" 0.45 control, 0.19 LSD | Confirmed; earlier run added | https://github.com/lexdoudkin/llms-on-drugs |
| 18 | `pnas-neuromod` has no licence | Corrected: permissive licence in `LICENSE.rtf` | https://github.com/decolab/pnas-neuromod |
| 19 | PNAS 2020 first author Kringelbach (was [UNVERIFIED]); laminar-model author Coronel; fit values | Could not verify online. Kringelbach matches the checker's background knowledge | https://pmc.ncbi.nlm.nih.gov/articles/PMC7196827 |
| 20 | No POMDP/agent simulation of psychedelic ego dissolution | One search found theory only, no implemented agent. Not proof | https://pmc.ncbi.nlm.nih.gov/articles/PMC8408766/ |
| 21 | No RNN or deep-RL agent with psychedelic gain | One search found none. Weakly tested | none |
| 22 | No LLM study with psychedelic signature and controls | **Overstated as first written:** `neuromod-llm-poc` was missing; gap and novelty statement narrowed | https://github.com/cneckar/neuromod-llm-poc |
| 23 | No peer-reviewed diffusion-model study of psychedelic perception | Could not re-search | none |
| 24 | Suzuki 2017 sample sizes and BF, Ruffini and Singleton numbers, Skipper, Brizzi, Alnagger, noise-detection paper (arXiv 2604.17465) | Could not verify (hosts blocked, no search) | as cited above |

**Worth a follow-up when search is available:** items 3, 6, 8, 21, 23 and 24, a counter-example sweep for gaps 4-10, and Thaler's 1995 paper.
