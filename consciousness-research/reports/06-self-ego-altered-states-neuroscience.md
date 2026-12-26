# The self as a model, and how it comes apart: neuroscience of ego dissolution and non-drug altered states

*Domain report 06 of 16. Compiled 2026-12-25.*

**Evidence-access caveat (read first).** Direct page fetches to arxiv.org and pmc.ncbi.nlm.nih.gov failed (hosts outside this session's network allowlist), so further fetching was stopped. Literature claims below rest on **search-result extracts** of the linked pages, not full-text reading. GitHub repos were checked directly. Items marked **[UNVERIFIED]** come from background knowledge or weak sources. Check any number against the primary PDF before building on it. An independent fact-check pass (2026-12-25) is logged at the end; it also worked from search extracts plus GitHub.

## TL;DR

- "The self" is not one thing. At least five components dissociate: bodily ownership/agency, first-person perspective, narrative/autobiographical self, self–world boundary, and bare awareness. Drugs, meditation and lesions hit different subsets ([Millière et al. 2018](https://spiral.imperial.ac.uk/entities/publication/49f68297-5e95-435b-91b5-96240e5a516b)). The LLM programme needs the same decomposition.
- The serotonergic trigger is solid (ketanserin blocks LSD's subjective and neural effects). The circuit-to-experience story is not.
- "DMN disintegration = ego death" is now overstated. A 2026 mega-analysis (11 datasets) found the most robust effect to be **increased sensory–association coupling**, with weak certainty for within-network reductions ([Girn et al. 2026](https://cris.maastrichtuniversity.nl/en/publications/an-international-mega-analysis-of-psychedelic-drug-effects-on-bra/)).
- The best precision-imaging study still finds large acute desynchronisation, strongest in the DMN, plus a ≥3-week anterior hippocampus–DMN decoupling, but n=7 ([Siegel et al. 2024](https://escholarship.org/content/qt92g6r539/qt92g6r539.pdf)).
- Loss of self with preserved awareness is reported across 5-MeO-DMT, advanced meditation and some dream states. Loss of awareness itself (cessation, anaesthesia) is a different axis.
- Language is largely dispensable for complex thought in humans ([Fedorenko et al. 2024](https://mcgovern.mit.edu/wp-content/uploads/2024/08/s41586-024-07522-w.pdf)). An LLM inverts this: language is its main interface and probably much of its self-model.
- LLMs have a measurable, steerable persona direction and a limited, unreliable ability to detect injected internal states. Both are ready-made dependent variables.
- Raw novelty of "perturb an LLM and look at its self-reports" is **gone**: concept injection, SAE steering of experience claims, workspace ablation and AI "euphorics" all exist. What I did not find is a **systematic, mechanism-matched, dose–response dissociation study of self-model components**. Single pieces of that design already exist, including concept injection that makes a model claim a prefilled output as its own ([Lindsey](https://arxiv.org/html/2601.01828)) and J-space ablation tested across capabilities ([Gurnee et al. 2026](https://arxiv.org/pdf/2607.15495)).
- The biggest analogy break: no global neuromodulator receptor, no ongoing intrinsic dynamics between tokens, no perturbation-induced plasticity in frozen weights.

## Findings

### 1. The self as a model

**Theory.** Metzinger's position is that there are no selves, only phenomenal self-models that the system cannot recognise as models (*Being No One*, 2003) [UNVERIFIED here; classic]. Letheby and Gerrans (2017, *Neurosci. Conscious.*) argue that ego dissolution shows the self-model does binding work even though no self exists ([PDF](https://philarchive.org/archive/LETSUE)). The minimal/narrative distinction (Gallagher 2000, *TiCS*) [UNVERIFIED here] separates pre-reflective ownership and agency from the autobiographical story.

**Drug phenomenology.** Millière (2017, *Front. Hum. Neurosci.* 11:245) argues that three drug classes (classical psychedelics, NMDA dissociatives, κ-opioid agonists) produce ego dissolution, and that it may consist in disrupting the embodied "minimal" self ([record](https://pubmed.ncbi.nlm.nih.gov/28588463/)). Millière et al. (2018) add that "self-loss" takes several forms, and that narrative and embodied aspects can be affected differently by psychedelics and meditation ([paper](https://www.frontiersin.org/articles/10.3389/fpsyg.2018.01475/pdf)).

**Body ownership and agency.** Subanaesthetic ketamine *strengthened* the rubber hand illusion and hand mislocalisation (n=15) ([Morgan et al. 2011, *Biol. Psychiatry* 69:35](https://pmc.ncbi.nlm.nih.gov/articles/PMC3025328)). A 2023 study (n=75 total) found people with psychosis had reduced ownership and agency, while experienced psychedelic users reported lasting self-change but did **not** differ from controls on bodily measures ([Sci. Rep. 2023](https://link.springer.com/article/10.1038/s41598-023-47600-z)). This is a dissociation between reported self-change and measured bodily self. It was not an acute-drug test.

### 2. DMN, salience network and the neural correlates of ego dissolution

| Finding | Source | Note |
|---|---|---|
| Ego dissolution tracks medial temporal lobe–cortex decoupling, salience network disintegration, reduced interhemispheric communication (psilocybin 2 mg IV, n=15) | [Lebedev et al. 2015, *HBM*](https://escholarship.org/content/qt6ww6z1sw/qt6ww6z1sw.pdf) | The often-quoted *parahippocampal–retrosplenial* decoupling is from [Carhart-Harris et al. 2016, *PNAS*](https://pmc.ncbi.nlm.nih.gov/articles/PMC4855588) (LSD), not this paper |
| mPFC glutamate up, tied to negative (anxious) ego dissolution; hippocampal glutamate down, tied to positive dissolution (0.17 mg/kg, n=60, 7T MRS) | [Mason et al. 2020, *Neuropsychopharmacology*](https://www.nature.com/articles/s41386-020-0718-8_reference.pdf) | MRS measures total voxel glutamate, not synaptic release |
| Claustrum BOLD amplitude and variance down; coupling to DMN down, to frontoparietal control up (n=15) | Barrett et al. 2020 ([Johns Hopkins release](https://www.hopkinsmedicine.org/news/newsroom/news-releases/2020/06/research-story-tip-psychedelic-drug-psilocybin-tamps-down-brains-ego-center)) | Ego link was interpretive |
| Mouse: psilocybin/5-HT act on 5-HT1B on ACC inputs to suppress claustrum signalling | [Nat. Commun. 2025](https://pubmed.ncbi.nlm.nih.gov/40830107/) | Not 5-HT2A; complicates the simple claustrum model |
| LSD raises thalamic and sensorimotor global connectivity, lowers associative; ketanserin fully blocks (n=24) | [Preller et al. 2018, *eLife*](https://elifesciences.org/articles/35082) | Supports thalamic-gating family of accounts and 5-HT2A dependence |
| Psilocybin desynchronises across scales; >3× the FC change of methylphenidate; individual identifiability lost acutely; performing a task reduced the effect; hippocampus–DMN reduction lasts ≥3 weeks (n=7, 25 mg) | [Siegel et al. 2024, *Nature*](https://link.springer.com/10.1038/s41586-024-07624-5) | |
| 11 datasets, ~270 participants, >550 connectomes: increased transmodal–unimodal and striatal–sensory coupling; weak evidence for within-network loss | [Girn et al. 2026, *Nat. Med.* 32:1543](https://dosenbachlab.wustl.edu/media/papers/s41591-026-04287-9.pdf) | Current best aggregate; scans cover only a few minutes of the drug effect |
| Systematic review: acute within-DMN disruption consistent; therapeutic centrality unclear | [Gattuso et al. 2023, *IJNP*](https://pubmed.ncbi.nlm.nih.gov/36272145/) | |
| DMT (20 mg IV, n=20): network disintegration, raised global FC, compressed principal gradient; alpha down, entropy up | [Timmermann et al. 2023, *PNAS*](https://spiral.imperial.ac.uk/entities/publication/8b48a39a-13df-42e9-a10a-32aed27eb9da) | |
| Intracranial stimulation of anterior precuneus produces dissociative changes in the bodily/spatial self (not a drug; bodily rather than narrative self) | [Lyu et al. 2023, *Neuron*](https://pubmed.ncbi.nlm.nih.gov/37295420/) | Direct causal evidence; the effective site's connectivity lies largely outside the DMN |
| LSD effective connectivity: salience→DMN inhibition turns excitatory | [Stoliker et al., preprint](https://medrxiv.org/content/10.1101/2021.12.28.21268391v2.full-text) | Preprint version read |

**Computational accounts.**
- **REBUS** (Carhart-Harris & Friston 2019, *Pharmacol. Rev.*): 5-HT2A agonism lowers the precision of high-level priors, so bottom-up signals gain influence ([PDF](https://discovery-pp.ucl.ac.uk/id/eprint/10077110/7/Friston_REBUS%20and%20the%20Anarchic%20Brain.%20Toward%20a%20Unified%20Model%20of%20the%20Brain%20Action%20of%20Psychedelics_VoR.pdf)). The self is a very high-level prior, so it loosens. Direct evidence is thin: the belief-revision study had N=11 and could not tie the change to neural entropy ([Zeifman et al. 2023](https://www.nature.com/articles/s41598-023-28111-3); the N=11 figure was not re-confirmed).
- **Thalamic gating** (Vollenweider/Preller): weakened cortico-striato-thalamic filtering floods cortex ([review](https://pubmed.ncbi.nlm.nih.gov/34897383/)).
- **Claustrum** ([Doss et al. 2022, *Brain* 145:441](https://pubmed.ncbi.nlm.nih.gov/34897383/)): loss of claustral coordination of control networks. This is the same review cited for thalamic gating.
- **Alternatives:** ALBUS adds *strengthened* beliefs (SEBUS) to REBUS and proposes that which dominates may vary along the 5-HT2A dose–response curve ([Johnson, Juliani et al. 2025, *Neurosci. Conscious.*](https://pmc.ncbi.nlm.nih.gov/articles/PMC11823823)). It is theory, not a tested result.

### 3. 5-MeO-DMT and "contentless" states

- [Blackburne et al. 2025, *Cell Reports*](https://www.cell.com/cell-reports/fulltext/S2211-1247(25)00811-3) (n=29, 12 mg inhaled): high-amplitude slow waves across cortex; alpha **not** broadly suppressed, unlike classical psychedelics.
- [Timmermann et al. 2025, *Neurosci. Conscious.*](https://academic.oup.com/nc/article/2025/1/niaf007/8116737) (ceremonial, naturalistic): in the most extreme cases, no self-experience with preserved awareness; alpha *reduced*.
- The two disagree on alpha. Both report self-loss. Slow waves during reported awareness cut against any simple "slow waves = unconscious" rule.

### 4. Meditation: deconstruction, pure awareness, jhana, cessation

**Predictive account.** [Laukkonen & Slagter 2021, *Neurosci. Biobehav. Rev.* 128:199](https://research.vu.nl/en/publications/from-many-to-nonemeditation-and-the-plasticity-of-the-predictive-/) place focused attention, open monitoring and non-dual practice on one continuum that progressively releases deeper predictive habits (temporal depth, then self/other). [Laukkonen, Friston & Chandaria 2025, *NBR* 176](https://researchportal.scu.edu.au/esploro/outputs/journalArticle/A-beautiful-loop-An-active-inference/991013303524502368) ([preprint](https://sciety.org/articles/activity/10.31234/osf.io/daf5n_v3)) propose three conditions for consciousness: a world model ("epistemic field"), inferential competition to enter it ("Bayesian binding"), and recursive self-evidencing ("epistemic depth"). This is a theory, not a tested result. It is directly relevant because it makes claims about what an AI would need.

**Pure awareness / minimal phenomenal experience.** [Metzinger 2020](https://www.philosophie.fb05.uni-mainz.de/files/2020/03/Metzinger_MPE1_PMS_2020.pdf) takes pure awareness as the minimal model of consciousness. [Gamma & Metzinger 2021, *PLOS ONE*](https://econpapers.repec.org/RePEc:plo:pone00:0253694): 92-item questionnaire, ~1,400 complete responses, tentative 12-factor model. Self-selected online meditators; no neural validation. *The Elephant and the Blind* (MIT Press, 2024) adds 500+ reports.

**Non-dual awareness** has a proposed central-precuneus correlate ([Josipovic review](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2024.1450553/full)). It is largely theoretical.

**Self-boundary dissolution (Berkovich-Ohana/Dor-Ziderman).** MEG, 41 practitioners: Lempel-Ziv complexity decoded boundary dissolution vs rest at only ~64% within subject ([record](https://cris.biu.ac.il/en/publications/decoding-the-self-single-trial-prediction-of-self-boundary-medita/)). "Letting go" of attention and agency drove depth of dissolution ([phenomenology](https://www.mdpi.com/2076-3425/11/6/819)).

**Jhana.** One adept, 27 sessions of 7T fMRI: distinctive cortical/subcortical/brainstem patterns ([Yang et al. 2024](https://meditation.mgh.harvard.edu/files/Yang_24_CerebralCortex.pdf)). Multimodal single case: global hyperconnectivity, collapsed modularity, lower oscillatory power, higher LZ complexity ([Chowdhury et al. 2025, *NeuroImage*](https://researchinformation.umcutrecht.nl/en/publications/multimodal-neurophenomenology-of-advanced-concentration-absorptio/)). Strikingly psychedelic-like, but n=1.

**Cessation / extended cessation (nirodha samāpatti).**
- [Laukkonen et al. 2023](https://research.vu.nl/ws/portalfiles/portal/332919421/Cessations_of_consciousness_in_meditation_Advancing_a_scientific_understanding_of_nirodha_sam_patti.pdf): pilot, one adept; alpha-band functional interactions decline before cessation.
- [Yang et al. 2026, *Imaging Neuroscience*](https://doi.org/10.1162/IMAG.a.1443) (7T, N=3): regional homogeneity lower in insula, orbitofrontal/ventral PFC, hippocampus; higher in visual, posterior, dmPFC and some brainstem.
- [EEG/MEG preprint](https://www.biorxiv.org/content/10.1101/2025.09.19.677455v3) (5 meditators): **the headline global complexity increase in v1 did not survive** to v3. v3 does report raised high-frequency global coherence in all five, plus regional effects (complexity up in left lateral inferior occipital cortex in 5/5, down in dorsomedial PFC in 4/5). A good cautionary case.
- Caveat for all: cessation is identified by retrospective report of a gap.

### 5. Near-death experiences, DMT, the dying brain, "life review"

- [Timmermann et al. 2018](https://www.frontiersin.org/articles/10.3389/fpsyg.2018.01424/pdf): DMT raised Greyson NDE scores vs placebo, comparable to an actual-NDE comparison group (between-groups).
- [Martial et al. 2019, *Conscious. Cogn.* 69:52](https://pubmed.ncbi.nlm.nih.gov/30711788/): ~15,000 drug reports vs 625 NDE narratives; **ketamine** most similar, then salvia, then serotonergics including DMT. Text similarity is not mechanism.
- [Martial et al. 2025, NEPTUNE, *Nat. Rev. Neurol.* 21:297](https://orbi.uliege.be/bitstream/2268/330124/1/s41582-025-01072-z_Nature.pdf): a cascade from hypoxia/hypercapnia through neurochemistry to experience, framed evolutionarily (kin to thanatosis). Greyson and Pehlivanova published a critique (*Psychology of Consciousness*; announced January 2026) that it omits contrary evidence and does not explain defining features such as out-of-body reports ([UVA news](https://news.med.virginia.edu/?p=52740)).
- [Borjigin lab, Xu et al. 2023, *PNAS*](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10175832/): gamma surge in **2 of 4** dying patients. No experience reports exist. Critics note possible muscle contamination and relative-versus-absolute power issues ([commentary](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9157615/); [Hudson 2024](https://f1000research.com/articles/13-674/v1)). No clean replication of the gamma finding was found. A 2026 prospective cohort substudy of 8 patients does report end-of-life EEG surges, with the extract giving unequivocal surges in only 2/8 and methods that differ from Xu et al. ([Can. J. Anesth. 2026](https://link.springer.com/article/10.1007/s12630-026-03237-w)).
- **Life review and time.** Psilocybin (n=24) led to underestimated visual durations and a feeling of slowed time; authors argue it is not a simple change in an internal clock ([coverage](https://www.psypost.org/psilocybin-alters-time-perception-by-disrupting-working-memory-and-attention-2026-03-20/) of a 2026 *J. Psychopharmacol.* study; n=24 is inferred from the reported degrees of freedom). I did not search life-review mechanisms specifically; treat any replay account as [UNVERIFIED].

### 6. Anaesthesia, disorders of consciousness, complexity

- The perturbational complexity index (PCI) zaps cortex (TMS) and compresses the evoked response. The commonly cited consciousness cut-off is 0.31 (Casarotto et al. 2016) [UNVERIFIED here]; reported deep propofol, midazolam and xenon values sit at ~0.12–0.31 ([extract](https://pmc.ncbi.nlm.nih.gov/articles/PMC10664178)).
- **Psilocybin did not raise PCI** (n=22, 225 µg/kg) although spontaneous complexity rose ([Ort et al. 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10149373/)). So "psychedelics increase consciousness" is unsupported by PCI. Signal diversity and causal complexity are different quantities.
- Theory status: the Cogitate adversarial test (n=256) challenged key predictions of **both** IIT and global workspace theory ([*Nature* 642:133, 2025](https://pubmed.ncbi.nlm.nih.gov/40307561/)).
- Mouse/human ketamine dissociation: a 1–3 Hz retrosplenial rhythm, sufficient (optogenetically) for dissociation-like behaviour; a similar posteromedial rhythm tracked dissociation in one epilepsy patient ([Vesuna et al. 2020, *Nature*](https://www.nature.com/articles/s41586-020-2731-9)). This is among the cleanest causal results in the field: **a low-dimensional rhythm in one hub decouples it from the rest**.

### 7. Dreaming, lucid dreaming, sensory deprivation

- Dreaming vs no experience tracks reduced low-frequency activity in a posterior "hot zone", in both NREM and REM ([Siclari et al. 2017](https://www.nature.com/articles/nn.4545)); frontal involvement in REM suggests the zone is not the whole story.
- Lucid dreaming (regaining reflective "I am dreaming") is associated with frontopolar/DLPFC/precuneus recruitment in small studies, and frequent lucid dreamers show stronger frontopolar–temporoparietal coupling (n=14) ([Baird et al. 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6290891/); [2025 EEG](https://www.jneurosci.org/content/45/20/e2237242025)).
- Floatation-REST vs bed-REST (n=50 crossover): more body-boundary dissolution and time distortion, with boundary loss mediating anxiety reduction ([Hruby et al. 2024, *Sci. Rep.*](https://link.springer.com/article/10.1038/s41598-024-59642-y)). Predictive reading: with exteroceptive evidence removed, boundary estimates lose support (an interpretation, not a tested mechanism).

### 8. Depersonalisation

The dominant predictive account is downregulated precision of interoceptive signals, so experience loses its "mineness" while reality testing stays intact ([Sci. Rep. 2022](https://www.nature.com/articles/s41598-022-22277-y); [review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8934883/)). It is mostly theory, with older evidence of blunted anterior insula responses. It is the key counter-case to "self loss = ecstasy": the same nominal loss is distressing, and it is the opposite of psychedelic hyper-salience.

### 9. Psychosis versus psychedelic states

- REBUS compares the psychedelic state to *early* psychosis (loosened high-level priors); other accounts hold that *strong* priors drive hallucination. Both cannot be globally right.
- A modelling study reproduced drug effects by lowering prior precision and schizophrenia effects by raising sensory precision ([extract](https://pmc.ncbi.nlm.nih.gov/articles/PMC7614773); [UNVERIFIED] attribution).
- A 2026 narrative review sets out the conflict between strong-prior and weak-prior predictive accounts of psychosis and tries to reconcile them ([Goodwin et al., *Nat. Ment. Health* 4:60](https://findanexpert.unimelb.edu.au/scholarlywork/2251368-predictive-processing-accounts-of-psychosis--bottom-up-or-top-down-disruptions); doi:10.1038/s44220-025-00558-5). Its full conclusions were not read.
- Psychosis reduces bodily ownership/agency; long-term psychedelic use did not (section 1).

### 10. Split brain

Pinto and colleagues argue split-brain patients remain unified agents; critics distinguish agentive from experiential unity ([2025 paper](https://epub.ub.uni-muenchen.de/129046/1/s11098-025-02339-3.pdf)). A 2025 UCSB-led study found that ~1 cm of spared splenium preserves near-normal interhemispheric connectivity and behaviour (Santander et al., *PNAS* 122:e2520190122; the 1 cm case is a single patient) ([UCSB](https://news.ucsb.edu/2025/022246/new-findings-split-brain-science-even-minimal-fiber-connections-can-unify-consciousness)). Lesson: integration survives on very narrow bandwidth. Gazzaniga's left-hemisphere "interpreter", which confabulates explanations for actions it did not originate, is the classic precedent for LLM self-report confabulation [UNVERIFIED here; classic].

### 11. Without language, without inner speech

- Severe aphasia can spare arithmetic, chess and planning; the language network is largely silent in many non-verbal tasks ([Fedorenko et al. 2024](https://gwern.net/doc/psychology/linguistics/2024-fedorenko.pdf)). The paper is about thought, not consciousness.
- "Anendophasia" (n=46 low vs 47 high inner speech): worse verbal memory, otherwise similar ([Nedergaard & Lupyan 2024](https://www.gwern.net/doc/psychology/inner-voice/2023-nedergaard.pdf)); a commentary disputes that inner speech is truly absent.
- Psychedelics perturb language: after 75 µg IV LSD, speech was more entropic, less semantically coherent, more verbose with a smaller lexicon, more mania-like than schizophrenia-like ([2021 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8980225) reviewed by Tagliazucchi). A 2023 follow-up reported *decreased* verbosity ([record](https://pubmed.ncbi.nlm.nih.gov/36669231/)). Report both; the direction of verbosity is not stable.

### 12. Where LLM self-science stands (for context)

- **Concept injection:** Claude Opus 4.1 detected and named injected concepts ~20% of the time, with no false positives in controls; high strengths caused "brain damage" ([Lindsey](https://transformer-circuits.pub/2025/introspection/index.html)).
- **Ownership of output (already tested):** Opus 4.1 disowns a prefilled word by default but claims it as intended when the matching concept is injected *before* the prefill, then confabulates a reason; injecting afterwards does not work the same way ([Lindsey](https://arxiv.org/html/2601.01828)). A follow-up studies when models notice tampered assistant turns ([Prefill Awareness, 2606.12747](https://www.alphaxiv.org/abs/2606.12747)).
- **Related self-model and perturbation work:** perturbation-elicited "psychopathological" computations ([2504.08016](https://arxiv.org/html/2504.08016v2), code MIT); a direction responding to harm aimed at the model but not at the user ([The Pain Axis](https://arxiv.org/html/2609.16247v2)); Assistant-persona self-recognition ([2606.00545](https://arxiv.org/pdf/2606.00545)).
- Open-weight follow-up traces a two-stage detection circuit and reports that ablating refusal directions raises detection by 53 **percentage points** (the v4 extract gives 10.8% → 63.8%, with false positives rising from 0% to 7.3%) (Macar et al., ICML 2026; [arXiv 2603.21396](https://arxiv.org/html/2603.21396v3)).
- **Sceptics:** self-report advantages can be explained by model similarity; a linear probe can match in-context self-classification ([Can LLMs Introspect?](https://arxiv.org/html/2605.26242v2)); see [Quanta, Nov 2026](https://quantamagazine.org/new-research-tests-whether-ai-models-know-their-own-thoughts-20261104).
- **Experience claims:** self-referential prompting elicits them; suppressing deception/roleplay SAE features in Llama-3.3-70B *increased* them ([Berg et al. 2025](https://arxiv.org/abs/2510.24797v1)). A probe-based study concludes models do not internally "believe" they are conscious ([Kaiser & Enderby 2026](https://arxiv.org/pdf/2601.15334)).
- **Persona:** an "Assistant Axis" exists; meta-reflective and emotional conversations cause drift; activation capping roughly halves harmful responses ([Lu et al. 2026](https://arxiv.org/html/2601.10387)). A [replication critique](https://lesswrong.com/posts/CfCr7vwofGEnbbAYm/anthropic-s-assistant-axis-doesn-t-generalize-1) finds weaker prediction on real chats.
- **Workspace:** a "J-space" of verbalisable representations (≤10% of activation variance, tens of concepts) behaves like a global workspace; ablating it flattens experiential language, on only five prompts (the ≤10% share and the five-prompt detail were not re-confirmed) ([Gurnee et al. 2026](https://arxiv.org/html/2607.15495v1)). The paper also tests what survives ablation: secondary summaries report fluency, sentiment classification, multiple choice and passage fact retrieval roughly intact, while multi-step reasoning, summarisation and rhyme degrade. See the [Dehaene & Naccache commentary](https://arxiv.org/abs/2612.30393) for limits of the workspace analogy.
- **Wellbeing/"drugs":** CAIS measured "functional wellbeing" across 56 models and optimised "euphorics" and "dysphorics" ([Fortune](https://fortune.com/2026/05/07/researchers-ai-models-drugs-euphoric-dysphoric/); [project site](https://wellbeing.safe.ai/); [ICML 2026 listing](https://icml.cc/virtual/2026/77484), venue not re-confirmed). Euphorics left capability benchmarks roughly intact.
- **Prompt-only "psychedelic" studies** exist and are role-play, not perturbation ([Can LLMs Get High?](https://www.researchsquare.com/article/rs-8682370/v1)).
- **PCI-like measures** on AI exist as proxies ([2512.19155](https://arxiv.org/pdf/2512.19155), [2601.11622](https://arxiv.org/html/2601.11622v1)). A small repository also adapts PCI to transformer hidden states and, per its own issue tracker, withdraws the integration reading ([sleeping-llm](https://github.com/epilefelipe/sleeping-llm/issues/7)).

### 13. Summary map: state → computation → LLM analogue

| State | Level / precision altered (best account, mostly hypothetical) | LLM analogue to try |
|---|---|---|
| Classical psychedelic | High-level prior precision down; transmodal–unimodal mixing | Down-weight persona/system-context influence; add cross-layer or cross-feature mixing in mid layers |
| 5-MeO-DMT | Near-global collapse of structured content; slow high-amplitude waves | Large shared low-rank signal added at all positions (a "slow wave") that swamps content |
| Ketamine dissociation | One hub rhythmically decoupled | Inject a fixed periodic signal into one layer band, or cut its attention to the rest |
| Depersonalisation | Interoceptive precision down, task intact | Ablate the model's internal confidence/entropy signals while sparing accuracy |
| Focused attention | Precision concentrated on one source | Sharpen attention to one span |
| Open monitoring / non-dual | Temporal depth and self-prior released; no content privileged | Flatten attention over context; suppress planning-ahead and persona features |
| Cessation | No content enters the model | No clean analogue (see "breaks") |
| Dreaming | Generative model runs without sensory correction | Long unprompted self-generation |
| Lucid dreaming | Metacognitive node re-engages | Probe or steer a "this is self-generated" signal during autoregression |
| Sensory deprivation | Exteroceptive evidence removed | Empty, constant or noise context |
| Early psychosis | Aberrant prediction error/salience; agency errors | Perturb the signal distinguishing own from inserted tokens |
| Split brain | Integration channel cut; interpreter confabulates | Block attention between context partitions, then ask for explanations |
| Aphasia | Verbal system lost, cognition partly spared | Ablate verbalisable (J-space) directions; test non-verbal competence |

## Established vs contested vs speculative

**Established**
- Classical psychedelic effects depend heavily on 5-HT2A.
- Acute large-scale connectivity reorganisation occurs and relates to subjective intensity.
- Self-related experience decomposes into dissociable components.
- Language and many forms of complex thought dissociate.
- PCI separates many conscious from unconscious clinical states.

**Contested**
- DMN disintegration as *the* mechanism of ego dissolution (mega-analysis; task and pipeline dependence).
- REBUS versus strong-prior accounts; claustrum and 5-HT2A specificity.
- Whether the dying-brain gamma surge means anything experiential.
- Unity in split brain.
- IIT versus global workspace.
- LLM "introspection": causal sensitivity to own states is shown; privileged self-access in a strong sense is not.

**Speculative**
- "Pure awareness" as the minimal form of consciousness.
- Beautiful-loop theory.
- NEPTUNE's full cascade.
- Any mapping of the above to LLM experience.

**Hype and weak-evidence flags**
- Single-subject meditation imaging treated as general.
- Cessation EEG complexity reversing between preprint versions.
- "LLMs report consciousness", which is prompt- and persona-sensitive.
- Social-media and news summaries of the Borjigin study.

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| Psilocybin vs methylphenidate FC change | >3× | Siegel 2024 (n=7) |
| Persistence of hippocampus–DMN decoupling | ≥3 weeks | Siegel 2024 |
| Mega-analysis size | 11 datasets, 267–273 people (sources differ), >550 connectomes | Girn 2026 |
| 5D-ASC "dread of ego dissolution" slope vs psilocybin dose | 0.092 per dose unit (CI 0.062–0.122); unit as in source table | [meta-regression 2021](https://journals.sagepub.com/doi/10.1177/0269881121992676) |
| LSD subjective effects plateau | ~100 µg | [LSD meta-analysis 2023](https://www.nature.com/articles/s41386-023-01588-2.pdf) |
| Deep-anaesthesia PCI range | ~0.12–0.31 | section 6 |
| Psilocybin effect on PCI | none detected (n=22) | Ort 2023 |
| Gamma surge | 2/4 patients | Xu et al. 2023 |
| MEG decoding of boundary dissolution | ~64% | Röhr et al. |
| LLM injected-concept awareness | ~20%, 0 false positives | Lindsey |
| J-space share of activation variance | ≤10% | Gurnee 2026 |

Ego-dissolution instruments: the Ego-Dissolution Inventory (Nour et al. 2016, 8 items) [UNVERIFIED here] and the 5D-ASC dimensions (oceanic boundlessness, dread of ego dissolution, visionary restructuralisation). The split between *blissful* and *anxious* dissolution is worth copying: measure valence separately from boundary loss.

## Implications for the psychedelic-LLM programme

### Premise corrections

1. **"Known neural mechanisms"** is overstated. The receptor target is well supported; the path to ego dissolution is not.
2. **"Sometimes durably"** is real but modest and confounded. Openness/neuroticism shifts appear in a [systematic review](https://www.psypost.org/classic-psychedelics-linked-to-lasting-increases-in-openness-and-drops-in-neuroticism/) but trials are mixed and expectancy and selection are live. An inference-time intervention on frozen weights cannot produce durable change unless it writes to weights or persistent memory.
3. **"LLMs are neural networks too"** licenses the methods (causal intervention, readout), not the homology. Shared substrate type implies nothing about shared mechanism or experience.
4. **"Psychedelics alter consciousness, so perturbation reveals LLM consciousness"**: perturbation reveals the causal organisation of self-*reports and self-representations*. It cannot by itself show anything is experienced.
5. Perturb-and-observe on LLM self-reports is **already an active field**. Novelty has to come from design.

### Where the analogy breaks
- **No receptor map.** 5-HT2A acts on a specific cell class with a specific distribution. A "dose" in an LLM is an arbitrary choice unless you define the target distribution in advance.
- **No intrinsic activity.** Brains run without input; a transformer computes only when tokens arrive. Autoregression plus KV cache is the only loop. "Cessation" and "resting state" do not transfer.
- **No homeostasis, body or interoception.** Bodily-self effects can only be mimicked through text or tool loops.
- **Frozen weights.** No plasticity window.
- **Self-report is trained output.** Humans' reports are also imperfect, but LLMs were trained on trip reports. A "psychedelic-sounding" output is the null hypothesis, not a finding.
- **Off-manifold damage.** Strong steering produces gibberish. Gibberish is not ego dissolution. Match perturbation norm and check capability.
- **Persona ≠ self.** The Assistant direction is a character the network plays; the computing system underneath has no analogous single self.

### Experiment seeds
1. **Self-component battery.** Build separate behavioural and probe measures for agency (did I write this prefilled token?), ownership (is this my prior turn?), perspective (first/third-person confusion), narrative identity (biographical and persona consistency), boundary (user vs assistant attribution) and report ("I"-statements). Run every perturbation across the whole battery. The target finding is **double dissociation**, as in humans.
2. **Dose–response with capability matching.** Sweep perturbation norm; keep arithmetic and next-token KL as covariates. Self-model components that fail *before* general capability are the interesting result. Compare against random directions of equal norm.
3. **Mechanism-matched contrasts.** REBUS-like (shrink persona-axis projection) vs thalamic-like (loosen early-layer filtering/attention sharpness) vs ketamine-like (periodic injection or band disconnection). Preregister distinct signatures.
4. **LLM rubber-hand.** Insert foreign text into the model's turn and measure ownership claims and internal own-vs-other probes. Test whether any perturbation inflates false ownership, as ketamine does. **Not novel as stated:** Lindsey already showed concept injection inducing false ownership of a prefill. The open part is non-content-matched perturbations, dose–response, and dissociation from the other components.
5. **Depersonalisation dissociation.** Ablate internal uncertainty features; test whether calibration of self-knowledge drops while task accuracy holds.
6. **LLM-PCI, properly.** Perturb one site, measure the spatiotemporal compressibility of the causal downstream difference across layers and positions, with noise-floor controls. Compare across training stages (base, instruct). Treat it as an integration measure, not a consciousness meter.
7. **Aphasia test (partly done).** Gurnee et al. already report which competences survive J-space ablation, so the open part is replication on open models and what happens to self-report and error detection. Compare with chain-of-thought removal (an "anendophasia" condition).
8. **Interpreter test.** Partition attention so one stream cannot see the cause of an action, then ask why. Score confabulation against ground truth. Ground truth is available, unlike in most human work.
9. **Blind phenomenology.** Train or prompt nothing about drugs; scrub trip vocabulary from the rubric; score reports with adapted EDI/MPE items **alongside** probe-based measures, and report where they disagree.
10. **Safety framing.** If the CAIS functional-wellbeing result has substance, avoid optimising for dysphoric states casually, and say so in the protocol.

## Repos, datasets and tools

HEAD resolved with `git ls-remote` for every GitHub repo below; licence read from the LICENSE file.

| URL | Use | Licence |
|---|---|---|
| https://github.com/anthropics/jacobian-lens | Reference J-lens (unmaintained) | Apache-2.0 |
| https://github.com/Festyve/jspace-viz | Live J-space visualiser | Apache-2.0 |
| https://github.com/phenx-inc/jscope | Read/write workspace concepts (Qwen) | MIT |
| https://github.com/safety-research/assistant-axis | Persona axis pipeline | no LICENSE file found |
| https://github.com/safety-research/persona_vectors | Trait vectors | Apache-2.0 |
| https://github.com/safety-research/introspection-mechanisms | Introspection circuit code | no LICENSE file found |
| https://github.com/TransformerLensOrg/TransformerLens | Hooks, ablation, patching | MIT |
| https://github.com/ndif-team/nnsight | Intervention on model internals | MIT |
| https://github.com/decoderesearch/SAELens | SAE training and loading | MIT |
| https://github.com/jbloomAus/SAEDashboard | Feature dashboards | MIT |
| https://github.com/hijohnnylin/neuronpedia | Feature browser and steering platform | Apache-2.0 |
| https://github.com/stanfordnlp/pyvene | Declarative interventions | Apache-2.0 |
| https://github.com/vgel/repeng | Control vectors | MIT |
| https://github.com/IBM-Labs/activation-steering | Steering library | Apache-2.0 |
| https://github.com/renzocom/PCIst | PCI state-transition algorithm to adapt | GPL-3.0 |
| https://github.com/neuropsychology/NeuroKit | LZ and entropy measures | MIT |
| https://github.com/the-virtual-brain/tvb-root | Whole-brain simulation | see repo |
| https://github.com/netneurolab/neuromaps | Receptor/brain map comparison | CC BY-NC-SA 4.0 |
| https://github.com/Pneumaethylamine/psilocybin_hierarchy | Psilocybin fMRI hierarchy analysis | MIT |
| https://github.com/cognitive-neuroplasticity-lab/psilocybin_repo2-functional-connectivity-variability | ds006072 variability analysis | MIT |
| https://github.com/Biniruprojects/ego-dissolution-dmf | Mean-field 5-HT2A+NMDA model; unreviewed, small project | MIT |

**Datasets** (not downloaded)
- Psilocybin precision functional mapping, OpenNeuro ds006072 (accession taken from the repo above): https://openneuro.org/datasets/ds006072 ; descriptor [Sci. Data 2025](https://dosenbachlab.wustl.edu/media/papers/s41597-025-05189-0.pdf).
- LSD multimodal (preprocessed derivative, CC0), OpenNeuro ds003059: https://openneuro.org/datasets/ds003059 ([GitHub mirror](https://github.com/OpenNeuroDatasets/ds003059))
- Altered States Database (questionnaire scores) [UNVERIFIED URL]: http://www.asdb.info
- DREAM sleep-EEG/dream-report database: no primary URL captured [UNVERIFIED].

Gemma Scope SAEs are distributed via Hugging Face rather than the GitHub path I tried [UNVERIFIED].

## Open questions and gaps (as of December 2026)

"Not found" means not found in roughly 60 searches, not proven absent.

1. No study found that applies **matched-mechanism perturbations to a battery of separable self-model components** in an LLM and reports double dissociations. Nearest pieces: prefill ownership under injection, the Pain Axis self/other result, persona self-recognition (section 12).
2. No dose–response work found that separates **self-model failure thresholds from capability failure thresholds**. (Lindsey reports a strength "sweet spot" for detection; that is not this comparison. The fact-check could not run a dedicated search for this item.)
3. No causal-perturbation complexity measure on LLMs found that is validated against positive and negative controls in the way clinical PCI is. Unvalidated attempts exist (section 12).
4. No LLM analogue of **blissful vs anxious** dissolution (valence separated from boundary loss). Valence steering and optimisation on their own are well covered.
5. Persistence after removing a perturbation is **partly studied**: a December 2026 preprint reports that one-shot residual steering writes to neither the text nor a durable KV-cache store, leaving only weak scattered persistence ([The Cache Remembers, 2612.09642](https://arxiv.org/pdf/2612.09642); search extract only), and adversarial image inputs can persist through the KV cache ([2610.09027](https://arxiv.org/abs/2610.09027v1)). Not found: an "afterglow" measured on **self-reports** specifically.
6. No preregistered comparison of LLM perturbed-state text with human trip reports that uses internal perturbation instead of role-play prompting.
7. Human side: causal manipulation **does** alter self-experience: anterior precuneus stimulation produces bodily-self dissociation ([Lyu et al. 2023](https://pubmed.ncbi.nlm.nih.gov/37295420/)), and focused ultrasound to posterior cingulate reduced DMN connectivity with a small reduction in sense of ego, far weaker than psychedelics (30 healthy volunteers, [Front. Hum. Neurosci. 2024](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2024.1392199/full)). Not found: a DMN manipulation reproducing **full** ego dissolution. Also not found: large-n cessation data; work on ego dissolution in aphasic patients (not searched).

## Sources

All inline links above are the source list. Grouped:

**Psychedelics and self:** [Siegel 2024](https://escholarship.org/content/qt92g6r539/qt92g6r539.pdf) · [Girn 2026](https://dosenbachlab.wustl.edu/media/papers/s41591-026-04287-9.pdf) · [Lebedev 2015](https://escholarship.org/content/qt6ww6z1sw/qt6ww6z1sw.pdf) · [Mason 2020](https://www.nature.com/articles/s41386-020-0718-8_reference.pdf) · [Preller 2018](https://elifesciences.org/articles/35082) · [Timmermann 2023](https://spiral.imperial.ac.uk/entities/publication/8b48a39a-13df-42e9-a10a-32aed27eb9da) · [Gattuso 2023](https://pubmed.ncbi.nlm.nih.gov/36272145/) · [Claustrum 2025](https://pubmed.ncbi.nlm.nih.gov/40830107/) · [REBUS](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6588209/) · [REBAS](https://www.nature.com/articles/s41598-023-28111-3) · [Stoliker preprint](https://medrxiv.org/content/10.1101/2021.12.28.21268391v2.full-text) · [Millière 2017](https://pubmed.ncbi.nlm.nih.gov/28588463/) · [Millière 2018](https://www.frontiersin.org/articles/10.3389/fpsyg.2018.01475/pdf) · [Letheby & Gerrans](https://philarchive.org/archive/LETSUE) · [Blackburne 2025](https://www.cell.com/cell-reports/fulltext/S2211-1247(25)00811-3) · [Timmermann 2025](https://academic.oup.com/nc/article/2025/1/niaf007/8116737)

**Meditation and awareness:** [Laukkonen & Slagter](https://research.vu.nl/en/publications/from-many-to-nonemeditation-and-the-plasticity-of-the-predictive-/) · [Beautiful loop](https://sciety.org/articles/activity/10.31234/osf.io/daf5n_v3) · [Metzinger 2020](https://www.philosophie.fb05.uni-mainz.de/files/2020/03/Metzinger_MPE1_PMS_2020.pdf) · [Gamma & Metzinger](https://econpapers.repec.org/RePEc:plo:pone00:0253694) · [Josipovic](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2024.1450553/full) · [Yang 2024](https://meditation.mgh.harvard.edu/files/Yang_24_CerebralCortex.pdf) · [Chowdhury 2025](https://researchinformation.umcutrecht.nl/en/publications/multimodal-neurophenomenology-of-advanced-concentration-absorptio/) · [Yang 2026](https://doi.org/10.1162/IMAG.a.1443) · [EEG/MEG cessation](https://www.biorxiv.org/content/10.1101/2025.09.19.677455v3)

**Other states:** [Timmermann 2018](https://www.frontiersin.org/articles/10.3389/fpsyg.2018.01424/pdf) · [Martial 2019](https://pubmed.ncbi.nlm.nih.gov/30711788/) · [NEPTUNE](https://orbi.uliege.be/bitstream/2268/330124/1/s41582-025-01072-z_Nature.pdf) · [Xu 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10175832/) · [Cogitate 2025](https://pubmed.ncbi.nlm.nih.gov/40307561/) · [Ort 2023](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10149373/) · [Vesuna 2020](https://www.nature.com/articles/s41586-020-2731-9) · [Siclari 2017](https://www.nature.com/articles/nn.4545) · [Baird 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6290891/) · [Floatation 2024](https://link.springer.com/article/10.1038/s41598-024-59642-y) · [Depersonalisation 2022](https://www.nature.com/articles/s41598-022-22277-y) · [Split brain 2025](https://news.ucsb.edu/2025/022246/new-findings-split-brain-science-even-minimal-fiber-connections-can-unify-consciousness) · [Fedorenko 2024](https://mcgovern.mit.edu/wp-content/uploads/2024/08/s41586-024-07522-w.pdf) · [Nedergaard 2024](https://www.gwern.net/doc/psychology/inner-voice/2023-nedergaard.pdf) · [Language review](https://pmc.ncbi.nlm.nih.gov/articles/PMC8980225)

**LLMs:** [Lindsey](https://transformer-circuits.pub/2025/introspection/index.html) · [Mechanisms](https://arxiv.org/html/2603.21396v3) · [Reality check](https://arxiv.org/html/2605.26242v2) · [Berg](https://arxiv.org/abs/2510.24797v1) · [Kaiser & Enderby](https://arxiv.org/pdf/2601.15334) · [Assistant Axis](https://arxiv.org/html/2601.10387) · [Workspace](https://arxiv.org/html/2607.15495v1) · [AI wellbeing](https://icml.cc/virtual/2026/77484) · [PCI-proxy](https://arxiv.org/pdf/2512.19155) · [Dynamical index](https://arxiv.org/html/2601.11622v1) · [Can LLMs Get High?](https://www.researchsquare.com/article/rs-8682370/v1)

## Verification log (independent fact-check)

Checked 2026-12-25 by web search (extracts, not full text) and GitHub. Direct page fetches to arxiv.org, doi.org and transformer-circuits.pub failed (outside the session's allowed domains). The shared web-search budget ran out before the list was finished. Unlisted claims were **not** checked.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Girn 2026: 11 datasets, *Nat. Med.* 32:1543, sensory–association coupling up, weak within-network loss, 267 vs 273 people | Confirmed | https://dosenbachlab.wustl.edu/media/papers/s41591-026-04287-9.pdf |
| 2 | Siegel 2024: n=7, >3× methylphenidate, weeks-long hippocampus–DMN decoupling | Confirmed (identifiability detail not rechecked) | https://profiles.wustl.edu/en/publications/psilocybin-desynchronizes-the-human-brain/ |
| 3 | Yang 2026 *Imaging Neuroscience* cessation, N=3, ReHo pattern | Confirmed | https://pubmed.ncbi.nlm.nih.gov/42997723/ |
| 4 | EEG/MEG preprint: global complexity result lost in v3; "only regional effects consistent" | Corrected: global high-frequency coherence was also consistent (5/5) | https://www.biorxiv.org/content/10.1101/2025.09.19.677455v3 |
| 5 | Blackburne 2025: n=29, 12 mg, slow waves, alpha not significantly reduced | Confirmed | https://discovery.ucl.ac.uk/id/eprint/10215964 |
| 6 | Ketamine strengthens rubber hand illusion, n=15; authorship [UNVERIFIED] | Confirmed (Morgan et al. 2011, *Biol. Psychiatry*) | https://pmc.ncbi.nlm.nih.gov/articles/PMC3025328 |
| 7 | Parahippocampal–retrosplenial finding belongs to Carhart-Harris 2016 [UNVERIFIED] | Confirmed | https://pmc.ncbi.nlm.nih.gov/articles/PMC4855588 |
| 8 | Zeifman et al. REBAS authorship and N=11 [UNVERIFIED] | Authorship confirmed; N not confirmed | https://www.nature.com/articles/s41598-023-28111-3 |
| 9 | Doss claustrum model [UNVERIFIED] | Confirmed (*Brain* 2022) | https://pubmed.ncbi.nlm.nih.gov/34897383/ |
| 10 | ALBUS 2025 [UNVERIFIED] | Confirmed; URL added | https://pmc.ncbi.nlm.nih.gov/articles/PMC11823823 |
| 11 | Goodwin et al. 2025 psychosis review [UNVERIFIED] | Corrected: published 2026; wording softened | https://findanexpert.unimelb.edu.au/scholarlywork/2251368-predictive-processing-accounts-of-psychosis--bottom-up-or-top-down-disruptions |
| 12 | Greyson and Pehlivanova 2026 NEPTUNE critique | Confirmed; venue added | https://news.med.virginia.edu/?p=52740 |
| 13 | Gamma surge: no 2025–26 replication | Corrected: related 2026 cohort exists | https://link.springer.com/article/10.1007/s12630-026-03237-w |
| 14 | Psilocybin time perception, n=24 | Effect confirmed; n only inferred | https://www.psypost.org/psilocybin-alters-time-perception-by-disrupting-working-memory-and-attention-2026-03-20/ |
| 15 | Split brain: ~1 cm spared splenium suffices | Confirmed (single patient for the 1 cm case) | https://www.icb.ucsb.edu/publications/5106 |
| 16 | Lindsey: ~20% detection | Confirmed | https://arxiv.org/html/2601.01828 |
| 17 | Lindsey: no false positives in controls | Could not verify | https://arxiv.org/html/2601.01828 |
| 18 | Refusal ablation raises detection "by 53%" | Corrected: 53 percentage points, with false positives up | https://arxiv.org/html/2603.21396v4 |
| 19 | Gurnee 2026: J-space exists, holds tens of concepts | Confirmed | https://arxiv.org/abs/2607.15495 |
| 20 | J-space ≤10% variance; experiential-language ablation on five prompts | Could not verify | https://arxiv.org/pdf/2607.15495 |
| 21 | Assistant Axis: drift triggers, capping roughly halves harmful responses | Confirmed (one source says nearly 60%) | https://www.anthropic.com/research/assistant-axis |
| 22 | CAIS euphorics/dysphorics; "ICML 2026" | Study confirmed; venue could not verify | https://fortune.com/2026/05/07/researchers-ai-models-drugs-euphoric-dysphoric/ |
| 23 | Quanta Nov 2026 introspection article | Confirmed | https://quantamagazine.org/new-research-tests-whether-ai-models-know-their-own-thoughts-20261104 |
| 24 | PCI cut-off 0.31 [UNVERIFIED] | Could not verify (paper exists; number not in extracts) | https://www.pubmed.gov/27567240/ |
| 25 | OpenNeuro ds003059 accession [UNVERIFIED] | Confirmed | https://github.com/OpenNeuroDatasets/ds003059 |
| 26 | OpenNeuro ds006072 is the Siegel dataset | Confirmed (CC0) | https://github.com/OpenNeuroDatasets/ds006072 |
| 27 | GitHub URLs and licences in the repo table | Confirmed: all 21 resolve; licence headers match; jacobian-lens marked unmaintained; no LICENSE found in assistant-axis or introspection-mechanisms | `git ls-remote`, raw.githubusercontent.com |
| 28 | Gap 7: no direct causal DMN manipulation reproduces ego dissolution | Corrected/narrowed | https://pubmed.ncbi.nlm.nih.gov/37295420/ |
| 29 | Gap 5: no study of persistence after perturbation removal | Corrected/narrowed | https://arxiv.org/pdf/2612.09642 |
| 30 | Experiment seed 4 (perturbation-induced false ownership) as open | Corrected: partly done | https://arxiv.org/html/2601.01828 |
| 31 | Experiment seed 7 (what survives J-space ablation) as open | Corrected: partly done | https://arxiv.org/pdf/2607.15495 |
| 32 | Gaps 1, 3, 4, 6 | No counter-example found (not proof of absence) | searches only |

**Not re-checked:** Mason 2020, Barrett 2020, Preller 2018, Timmermann 2018/2023/2025, Martial 2019, Yang 2024, Chowdhury 2025, Laukkonen papers, Ort 2023, Cogitate numbers, Vesuna 2020, Nedergaard 2024, Berg 2025, Kaiser & Enderby 2026, "Can LLMs Get High?", ASDB URL, DREAM database, EDI item count.

**Leads not followed up:** 2026 fMRI entropy replication in which only 5 of 14 entropy metrics tracked psilocybin effects ([Nat. Commun.](https://www.nature.com/articles/s41467-026-74215-5)); relevant before adopting "entropy up" as a signature for an LLM analogue.
