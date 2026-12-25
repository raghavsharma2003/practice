# Systems neuroscience and computational theories of the psychedelic state

*Domain report 08. Compiled 2026-12-25.*

**How this was sourced (read first).** WebFetch and curl could not reach publisher, PMC, arXiv or bioRxiv pages in this environment. Literature claims therefore rest on search-tool extracts of abstracts and partial full texts, not on my reading whole papers. Claims about code and datasets come from cloning the repositories and reading them. Tags:
- no tag: the claim appeared in a search extract of the primary paper, repository or dataset record
- **[S]**: secondary source only (press, blog, summary)
- **[UNVERIFIED]**: background knowledge or a detail I could not confirm
- **[own calc]**: a small synthetic simulation I ran for this report, not a published result

Before pre-registering anything, check exact effect sizes against the PDFs.

## TL;DR

- **The best-supported large-scale signature is hyper-coupling between transmodal and unimodal networks, not "DMN disintegration".** The 2026 Nature Medicine mega-analysis (11 fMRI datasets, 5 drugs) found stronger association-to-sensory coupling. Within-network reductions were only weak to moderate, selective and variable ([Girn et al. 2026](https://www.nature.com/articles/s41591-026-04287-9)).
- **"Brain entropy" is not one thing.** In the main independent replication, 5 of 14 published fMRI entropy metrics tracked psilocybin across denoising pipelines, and the metrics correlated poorly with each other ([McCulloch et al. 2026](https://www.nature.com/articles/s41467-026-74215-5)).
- **Lempel-Ziv (LZ) increase is robust in M/EEG but not specific.** In fMRI, amphetamine and MDMA raise LZ too ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1)).
- **Spontaneous and perturbational complexity dissociate.** Psilocybin raises spontaneous LZ but leaves TMS-EEG PCI unchanged ([Ort et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373)). This is probably the most useful single fact for the LLM programme.
- **The 2026 result most hostile to "more noise = more psychedelic":** in 62 people, psilocybin brain trajectories were *more* organised by context, and this scaled with self-dissolution ([Stoliker et al., Nature 2026](https://www.nature.com/articles/s41586-026-10910-z)).
- **REBUS is influential but under-tested.** Travelling-wave and hierarchy-flattening data support it. Null psychophysics, reduced bottom-up DMN propagation, reduced mouse V1 drive and a top-down "oneirogen" model cut against its simple form.
- **Compounds differ qualitatively.** 5-MeO-DMT is reported to *steepen* the energy landscape and lower dimensionality, whereas LSD and psilocybin are reported to flatten it.
- **"Closer to criticality" is contested.** DMT moved alpha/theta dynamics *away* from criticality, in the subcritical direction, in proportion to self-dissolution.
- **BOLD has a pharmacological confound:** 5-HT2A agonists alter neurovascular coupling. LLMs have no such problem, which is a real advantage of the programme.
- **Nearly every measure ports to transformers, but several port trivially or misleadingly.** RMSNorm hides uniform gain, NGSC depends on token count, LZ depends on neuron ordering, and short-horizon control energy reduces to Euclidean distance.
- **The niche is crowded at the "drugs for LLMs" level.** Besides prompted "trips" and sampler presets, repositories already apply activation, attention and steering interventions named after psychedelics *and* stimulants, some with placebo or random-direction controls ([neuromod-llm-poc](https://github.com/cneckar/neuromod-llm-poc), [LLM-Drug](https://github.com/nhasseilyas2-jpg/LLM-Drug), [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering)). The narrower claim that survives: I found none that runs the neuroscience metric battery with KL-matched doses and controls. This rests on a partial search (see the verification log).

## Findings

### 1. Theories, and what each one predicts

| Theory | Core claim | Discriminating prediction | Status |
|---|---|---|---|
| **Entropic brain** (EBH: 2014; [revisited 2018](https://www.researchgate.net/publication/323842189_The_entropic_brain_-_Revisited); ["today" 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13634631)) | Entropy of spontaneous activity indexes richness of experience, within limits | Entropy rises with dose and richness | Direction supported in M/EEG; construct validity contested |
| **REBUS** ([Carhart-Harris & Friston 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6588209)) | Relaxed precision of high-level priors liberates bottom-up flow | Weaker prior influence, more forward flow | Partial and mostly indirect |
| **ALBUS/SEBUS** ([Safron et al. 2025](https://academic.oup.com/nc/article/2025/1/niae038/8011394)) | Beliefs may be strengthened or relaxed; REBUS may mainly describe very high 5-HT2A agonism | Non-monotonic dose curve | Theory paper, no new data |
| **REBAS** ([Zeifman et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11779827/)) | Acute relaxation leads to lasting revision | Acute entropy predicts later belief change | N = 11, exploratory |
| **CSTC gating** (Vollenweider & Geyer) | Impaired thalamic filtering floods cortex | More thalamus-to-cortex drive | Pathway-specific support, not general flooding |
| **CCC** ([Doss et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9014750)) | 5-HT2A disruption of claustrum-cortex coupling attenuates canonical network states | Loss of a small hub's coordination destabilises networks | Early and mixed |
| **Canalization/TEMP** ([Carhart-Harris et al. 2023](https://www.pubmed.gov/36584883/)) | Psychopathology (the p-factor) reflects over-precise, canalized models; TEMP raises variance | Transient plasticity plus context escapes the canal | Conceptual |
| **Deep CANAL** ([2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10965250)) | Pathology arises from too much *or* too little canalization; links to overfitting and plasticity loss | Distinct inference- and learning-level failures | Conceptual, already in ML terms |
| **Neural annealing** ([QRI/Johnson](https://www.lesswrong.com/posts/zcYJBTGYtcftxefz9/neural-annealing-toward-a-neural-theory-of-everything)) | Energy accumulates, a metastability threshold is crossed, then cooling into new patterns | Benefit depends on the cooling schedule | Non-peer-reviewed; "energy" poorly operationalised |
| **Oneirogen** ([Bredenberg et al., eLife](https://elifesciences.org/articles/105968)) | Psychedelics partly shift a Wake-Sleep network toward the generative (top-down) mode | More stimulus-conditioned variability, *top-down* driven | Working neural-network model; reviewers doubted 5-HT2A specificity |
| **Complex brain** ([Mago et al. 2026](https://arxiv.org/abs/2605.16146)) | Entropy rises both when content increases *and* when it is minimal; complexity, not entropy, tracks content | Perturbational or dynamical complexity separates the two | Preprint; authors include Carhart-Harris and Friston |

Three points matter for downstream use.

1. **REBUS uses two different entropies.** The paper itself distinguishes entropy of neuronal fluctuations over time from uncertainty of the beliefs those fluctuations encode ([REBUS 2019](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6588209/)). An LLM exposes both separately: activation-trajectory entropy, and next-token or posterior entropy. They need not move together, so testing their coupling is a direct test of a REBUS bridging assumption.
2. **EBH's own authors now concede an "entropy-content conundrum"** (Mago et al. 2026). Raising entropy cannot by itself count as raising "richness".
3. **REBUS and the oneirogen model make opposite directional predictions.** Both cite apical-dendrite or deep-pyramidal 5-HT2A biology. This is a live theoretical conflict, not a detail.

Earlier critiques include Papo's commentary, which argued that entropy is ill-suited per se to characterising brain activity, that the "entropy" used is not a genuine configurational entropy, and that a few hundred time points cannot establish temporal scaling ([Papo 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC5004455)). For a debate summary see [Rankaduwa & Owen 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10072236).

### 2. Functional connectivity: what survived pooling

- **Mega-analysis.** Eleven resting-state datasets covering psilocybin, LSD, mescaline, DMT and ayahuasca. Extracts give n = 273; press gives 267 participants and over 500 sessions **[S]**. The core signature was increased FC between transmodal (default, frontoparietal, limbic) and unimodal (visual, somatomotor) networks. Psilocybin and LSD profiles were highly similar. DMT looked like an amplified version with wide uncertainty. Ayahuasca (n = 9) was idiosyncratic. Weak within-network reductions contrast with several single-site reports ([Girn et al. 2026](https://www.nature.com/articles/s41591-026-04287-9)). Caudate and putamen changes were consistent and thalamic changes weaker than expected **[S]** ([StudyFinds](https://studyfinds.com/psychedelics-same-brain-pattern/)).
- **An earlier meta-analysis** reported significant between-network increases *and* significant within-network decreases, with high heterogeneity and risk of bias ([Shinozuka et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11618481/); a [2025 correction](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615698/) concerned duplicated questionnaire data). The two pooled analyses disagree on the strength of "disintegration", not on desegregation.
- **Precision mapping.** Seven adults had dense repeated fMRI, with methylphenidate as active comparator. Psilocybin changed FC more than 3× as much as methylphenidate, driven by desynchronisation across scales. A perceptual task reduced the effect. Anterior hippocampus-DMN FC stayed lower for weeks ([Siegel et al. 2024](https://www.nature.com/articles/s41586-024-07624-5); design confirmed in [ds006072](https://github.com/OpenNeuroDatasets/ds006072), four participants re-dosed). N = 7 is the main limitation.
- **LSD multimodal.** Visual cortex blood flow rose, visual alpha fell and V1 connectivity expanded. Ego-dissolution tracked reduced parahippocampal-retrosplenial FC, *not* the visual changes ([Carhart-Harris et al. 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4855588)). "Visual" and "self" effects are separable, so an LLM battery needs separate readouts for each.
- **Global connectivity is unsettled.**
  - LSD increased global FC, linked to ego-dissolution ([Tagliazucchi et al. 2016](https://www.repository.cam.ac.uk/bitstream/1810/253667/1/Tagliazucchi%20et%20al%202016%20Current%20Biology.pdf)).
  - Preller et al. found LSD *reduced* associative and *increased* sensorimotor global connectivity, fully blocked by ketanserin. Reviewers stressed dependence on global signal regression ([eLife 2018](https://elifesciences.org/articles/35082)).
  - The 62-person psilocybin study found the reverse: *up* in associative, *down* in sensory areas ([Stoliker et al. 2026](https://www.biorxiv.org/content/10.1101/2025.03.09.642197v3)).
  - Drug, preprocessing and context all differ, so do not quote a sign without them.
- **Individual signatures.** Connectomes became *more* distinct between people under psilocybin, with idiosyncrasy shifting from frontoparietal to default network ([Tolle et al. 2024](https://infoscience.epfl.ch/handle/20.500.14299/206564)). Convergence on one generic "tripping" pattern is the wrong target.

### 3. Hierarchy, gradients and direction of flow

- **Gradient compression.** The principal unimodal-transmodal gradient contracted under LSD (N = 15) and psilocybin (N = 9), tracking ego-dissolution ([Girn et al. 2022](https://www.biorxiv.org/content/10.1101/2020.05.01.072314v1.full.pdf)). It was compressed again under DMT ([Timmermann et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/pmid/36940333)).
- **DMT EEG-fMRI.** In 20 volunteers given 20 mg IV, global FC rose, networks disintegrated and desegregated, and the gradient compressed. These changes correlated with lower alpha power and higher EEG entropy (same source). The [public repo](https://github.com/timmer500/DMT_Imaging) says only 15 of the 20 survived motion correction, a reminder of how small these samples are.
- **Travelling waves.** At rest, alpha waves travel mostly backward (top-down). DMT reduced backward and increased forward waves ([Alamia et al. 2020](https://elifesciences.org/articles/59784)), and the 2023 dataset agreed. Reviewers questioned sensor-level interpretation. A 2026 fMRI preprint reports *shorter* propagation durations under classical psychedelics, but disorganisation without a consistent directional shift under 5-MeO-DMT **[partly S]** ([bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.05.27.728182v1.full)).
- **Direct tension with the forward-shift story.** Across human fMRI and mouse calcium imaging, LSD, psilocybin and MDMA attenuated hierarchically *ascending* propagations in the DMN ([PNAS 2026](https://www.pnas.org/doi/10.1073/pnas.2522000123)). MDMA's inclusion also weakens psychedelic specificity.
- **Directed flow falls overall.** Granger causality decreased under LSD, psilocybin and ketamine, while *undirected* coupling rose under LSD ([Barnett et al. 2020](https://www.biorxiv.org/content/10.1101/703660v1.full.pdf)). LSD also reduced irreversibility (directional asymmetry) in MEG, and classifiers using a hierarchy metric beat ordinary FC ([Shinozuka et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12319965/)). "More connected" and "less directed" hold together.
- **Thalamus and claustrum.**
  - LSD increased thalamus-to-PCC effective connectivity in a 5-HT2A-dependent way, while other CSTC pathways weakened ([Preller et al. 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6377471)).
  - LSD elevated thalamic global connectivity where amphetamines did not **[S for this contrast]** ([Avram et al. 2024](https://www.nature.com/articles/s41380-024-02734-y)).
  - Psilocybin reduced claustrum BOLD variance ([2020](https://doaj.org/article/a185df65b7024a458d73a929fe1097a6)). A 2025 preprint finds *enhanced* claustral inhibition of cortex ([bioRxiv](https://www.biorxiv.org/content/10.1101/2025.09.07.674759.full.pdf)). A mouse study implicates presynaptic **5-HT1B**, not 5-HT2A ([Nat Commun 2025](https://pubmed.ncbi.nlm.nih.gov/40830107/)).

### 4. Entropy, complexity, oscillations

- **M/EEG LZ up, alpha down.** Ketamine (n = 19), LSD (15) and psilocybin (14) raised MEG signal diversity beyond spectral change, most clearly in *single-channel* LZ, i.e. temporal rather than spatial diversity ([Schartner et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5396066)). Broadband power decreases were attributed to deep-pyramidal excitability ([Muthukumaraswamy et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC6864083)). DMT showed the same alpha drop and diversity rise ([Timmermann et al. 2019](https://www.nature.com/articles/s41598-019-51974-4)). Source-resolved MEG in 17 people adds *faster* alpha/beta peaks and higher fractal dimension under LSD ([Subramani et al. 2026](https://www.nature.com/articles/s42003-026-10629-7)).
- **Context dependence.** LSD raises LZ in every condition, most with eyes closed. External stimulation raises baseline entropy and shrinks the drug effect ([Mediano et al. 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10853937)). This agrees with Siegel's task effect. **An LLM always processing a prompt is closer to "eyes open, on task" than to rest.**
- **fMRI entropy replication.** 28 people, 121 scans, 14 metrics: five tracked psilocybin robustly. A search extract reports that NGSC replicated. A preprint version found positive associations for path-length entropy, instantaneous-correlation entropy, state switching and short-scale sample entropy, no consistent effect for 8 of 14, and *inconsistent* LZ ([preprint](https://www.medrxiv.org/content/10.1101/2023.07.03.23292164.full.pdf); [published](https://www.nature.com/articles/s41467-026-74215-5)). Counts shifted between versions (7/12, 8/13, 8/14).
- **Specificity.** In 79 people and 255 sessions, short-timescale multiscale entropy, dynamic-conditional-correlation entropy and meta-state complexity were psychedelic-specific relative to stimulants. LZ, spatial complexity and lower modularity were shared ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1)).
- **PCI dissociation.** N = 22, psilocybin vs placebo: PCI unchanged, spontaneous LZ up ([Ort et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373)). A mean-field model implementing 5-HT2A activation as reduced leak-K⁺ conductance reproduces it ([Martin, Cofré & Destexhe](https://www.biorxiv.org/content/10.1101/2025.10.20.683366.full.pdf)).
- **Criticality.** LSD reportedly moved low-frequency dynamics toward edge-of-chaos ([review by Girn et al. 2023](https://www.imera.fr/wp-content/uploads/2025/02/girn_2023_complex-systems-theory-psychedelics.pdf)). DMT reduced long-range temporal correlations in alpha/theta in the subcritical direction: with self-dissolution, theta r(25) = −0.61 and alpha r(25) = −0.56 ([Irrmischer et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12809620/)). Measures and frequency ranges differ, so "psychedelics push the brain toward criticality" should not be stated as fact.

### 5. Energy landscapes, harmonics, whole-brain models, information decomposition

- **Control energy.** LSD and psilocybin lowered the network-control energy for transitions between k-means brain states. The effect tracked entropy and was linked to 5-HT2A maps ([Singleton et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC9530221)). DMT lowered global control energy in step with EEG diversity and intensity (N = 14, [Singleton et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12008288/)).
  - **Interpretive caution from the code.** The [released scripts](https://github.com/singlesp/energy_landscape) set horizon `T = 0.001`. At that horizon, minimum control energy is mathematically ≈ ‖x₀ − x_f‖²/T (receptor-weighted input matrices give a weighted version of this distance), so the connectome barely matters. `T_sweep_sps.m` sweeps T from 0.001 upward to match empirical transition probabilities, and the DMT code ([DMT_NCT](https://github.com/singlesp/DMT_NCT)) uses `T = 1`, not 0.001. On a synthetic network I get r = 1.00 with squared distance at T = 0.001, 0.81 at T = 1 and 0.55 at T = 3 **[own calc]**. A recheck on the released 461-parcel LSD connectome, with centroids re-clustered from the released time series, gave r = 1.00, 0.97 and 0.52, so at T = 1 the measure is still mostly distance on the real data. "Flattened landscape" may then largely mean "state centroids moved closer together". I have not confirmed which horizon each published figure used, nor whether the authors address this.
- **5-MeO-DMT goes the other way.** 29 people, 64-channel EEG: amplified, disorganised slow waves and a *low-dimensional steady state on a steepened energy landscape* ([Blackburne et al. 2025](https://www.cell.com/cell-reports/fulltext/S2211-1247(25)00811-3)). A naturalistic study reported alpha and beta reductions ([Timmermann et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12010161/)).
- **Connectome harmonics.** Energy shifts from low to high spatial frequency and the repertoire broadens. The LSD original is Atasoy et al. 2017 **[UNVERIFIED directly]**. Extended to DMT, tracking intensity over time ([Vohryzek et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12518839/)). LSD and ketamine show the opposite harmonic signature to loss of consciousness, read as function decoupling from structure ([Luppi et al. 2023](https://www.nature.com/articles/s42003-023-04474-1)).
- **Turbulence.** Local synchrony (vorticity) analysis gave drug-specific signatures and a compressed functional hierarchy ([Cruzat et al. 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC11117113)).
- **Receptor-informed models.**
  - LSD modelled as 5-HT2A-map-weighted *neuronal gain* ([Deco et al. 2018](https://core.ac.uk/download/185627841.pdf)).
  - Psilocybin needs mutual coupling between neuronal and serotonin-release dynamics ([Kringelbach et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7196827)).
  - Gain modulation reproduces the entropy rise, but its regional pattern follows *anatomical topology* more than receptor density ([Herzog et al. 2023](https://link.springer.com/article/10.1038/s41598-023-32649-7), the corrected republication of a retracted 2020 paper; cite only the 2023 one). The topology claim appears in the 2020 text; confirm it in 2023.
  - A DMT model with a drug-timed bifurcation parameter shows transient heightened reactivity in frontoparietal and visual regions ([Piccinini et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11897362/)).
- **Synergy and redundancy.** Raw information atoms fall under LSD, psilocybin and ketamine. After null-model normalisation (NuMIT), synergy is *higher* and redundancy lower ([Liardi et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12614810/)). An October 2026 ΦID preprint (80 people, five compounds) finds lower time-delayed mutual information and weaker self-coupling. A relative "Oneness" measure rises for classical psychedelics and *falls* for 5-MeO-DMT ([bioRxiv 2026](https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full)). The conclusion flips with normalisation, so normalisation must be fixed in advance.

### 6. Do priors actually relax?

- **For:** forward-wave shift; gradient and hierarchy flattening; negative self-belief confidence fell with 25 mg psilocybin and tracked entropy at 1 h (r = −0.84, N = 11, exploratory) ([Zeifman et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11779827/)); LSD raised reward and punishment *learning rates* and lowered choice stickiness ([Kanen et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10600934/)).
- **Against or neutral:** 10-20 µg LSD altered subjective vision but not contrast surround suppression ([Jaeckel et al. 2026](https://academic.oup.com/nc/article/2026/1/niag050/8767333)), though surround suppression is a debatable proxy for a high-level prior and doses were low. Mouse V1 shows reduced visual drive under a 5-HT2A agonist **[S]** ([Inverse](https://www.inverse.com/article/54359-hallucination-neuron-visual-cortex)). Kanen's data also show *stronger* influence of initial learning on perseveration.
- **False insight.** Psychedelics may induce false insights and beliefs ([integrated theory, 2024](https://www.nature.com/articles/s44271-024-00120-6)). That matters if an LLM "under influence" reports profundity.
- **Verdict:** a precision change is plausible. "Uniform relaxation of high-level priors" has not been cleanly demonstrated.

### 7. Lasting change

- After a first 25 mg dose (28 volunteers; 1 mg first, *fixed order*): decreased axial diffusivity in prefrontal-subcortical tracts at one month, correlating with reduced modularity, but *no* mass-univariate network change. EEG entropy at 1-2 h predicted one-month well-being, mediated by next-day insight ([Lyons et al. 2026](https://www.nature.com/articles/s41467-026-71962-3)); reported r = 0.66 **[S]**.
- One-week and one-month effects on affect and resting connectivity come from a 12-person open-label pilot ([Barrett et al. 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7010702)). In depression (N = 24), cognitive and neural flexibility rose but did not track clinical benefit ([Doss et al. 2021](https://doaj.org/article/86a0e8c36d244f1fa71b11da3c3a46b2)). The modularity-antidepressant claim ([Daws et al. 2022](https://www.nature.com/articles/s41591-022-01744-z)) drew a published dispute **[S]** ([Vice](https://www.vice.com/en/article/inside-the-dispute-over-a-high-profile-psychedelic-study)).

## Established vs contested vs speculative

**Reasonably established**
- Alpha power falls and spontaneous M/EEG diversity rises under classical psychedelics.
- Between-network, especially transmodal-unimodal, coupling rises in fMRI.
- LSD effects are 5-HT2A-dependent in humans (ketanserin blockade).
- Task engagement and stimulation reduce the neural effect.

**Contested**
- DMN disintegration as *the* signature: weak when pooled, and partly shared with non-psychedelics.
- fMRI brain entropy as a single construct; fMRI LZ in particular.
- Direction of information flow. Forward waves up (EEG, DMT) conflicts with ascending DMN propagation down (fMRI/calcium) and Granger causality down (MEG).
- Direction relative to criticality. Sign of global-connectivity change.
- Thalamic gating and claustral mechanisms.

**Speculative**
- Entropy as richness of experience. Canalization as the p-factor. Annealing as a mechanism rather than a metaphor. Any inference from these measures to consciousness in a non-biological system.

**Cross-cutting threats to validity**
- *Neurovascular confound.* 5-HT2A agonism dissociates neuronal from hemodynamic signals in mice and alters human response functions ([Nat Neurosci 2025](https://www.nature.com/articles/s41593-025-02069-z)). A 2026 preprint reports delayed resting coupling in receptor-dense regions ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.10.09.758082v1.full)).
- *Dataset reuse.* The open LSD set has 15 usable participants after four motion exclusions ([ds003059](https://github.com/OpenNeuroDatasets/ds003059)) and underlies several "independent" theoretical confirmations. Convergence across metrics on the same 15 people is not replication.
- *Functional unblinding and expectancy*, open-label designs, small N, analytic flexibility ([DMN systematic review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10032309/); [2025 critical appraisal](https://www.sciencedirect.com/science/article/pii/S016503272501777X)).
- *Author overlap* between the main theorists and much of the supporting evidence.

## Quantitative anchors

| Anchor | Value | Source |
|---|---|---|
| FC change, psilocybin vs methylphenidate | > 3× (N = 7) | Siegel 2024 |
| Mega-analysis size | 11 datasets; psilocybin n = 106, LSD n = 119, ayahuasca n = 9 | Girn 2026 |
| fMRI entropy metrics robust to pipeline | 5 / 14 (N = 28, 121 scans) | McCulloch 2026 |
| PCI under psilocybin | no significant change (N = 22) | Ort 2023 |
| LRTC change vs self-dissolution, DMT | theta r = −0.61, alpha r = −0.56 | Irrmischer 2025 |
| Entropy vs drop in negative self-belief confidence | r = −0.84 / −0.79 / −0.60 at 1 / 2 / 4.5 h (N = 11) | Zeifman 2025 |
| Largest single-site imaging sample | 62 people, 19 mg, 4 contexts, fMRI + EEG | Stoliker 2026 |
| Single-dose structural follow-up | N = 28, 1 month | Lyons 2026 |
| Text generation "critical temperature" | T_c ≈ 1 | [arXiv 2406.05335](https://arxiv.org/pdf/2406.05335) |
| Prompted LLM "trip": standardised MEQ-30 | 0.046 neutral vs 0.748 psychedelic prompt | [Haifa preprint 2026](https://www.researchsquare.com/article/rs-8682370/v1) |
| Residual damping in Qwen2.5-1.5B: Spearman(α, PCI-like LZ), α = residual scale (1 = intact) | −0.97, i.e. a *broken* model scores *higher* | [sleeping-llm](https://github.com/epilefelipe/sleeping-llm) |

Expect true neuroscience effects to be smaller than single-site correlations suggest. r ≈ 0.8 at N = 11 is not an effect-size target.

## Implications for the psychedelic-LLM programme

### A. Notation, and three choices to fix first

Let **H[ℓ, t, d]** be residual activations (layer, token, dimension), **A[ℓ, h, t, s]** attention, **z[ℓ, t, k]** SAE feature activations and **p_t** next-token probabilities.

1. **What counts as time?** *Token-time* (t at fixed ℓ) is the best analogue of a recording. *Depth-time* (ℓ at fixed t) is a short feed-forward trajectory. Never mix them silently.
2. **What counts as a region?** Attention heads, SAE feature clusters, or residual PCs. Raw residual dimensions are a poor choice because the basis is largely arbitrary and has no spatial adjacency.
3. **Teacher-forced or free-running?** *Teacher-forced* (identical text, drug on or off) isolates state change. *Free-running* mixes in self-generated input. Report both, and make teacher-forced primary. The closest thing to "rest" is generation from a minimal prompt.

### B. Every measure, translated

| Brain measure | Exact transformer computation | Watch out for |
|---|---|---|
| **NGSC / spatial entropy** (Siegel) | Centre X = H[ℓ,:,:] over t; eigenvalues λᵢ of the covariance, pᵢ = λᵢ/Σλ; −Σpᵢ log pᵢ / log m | Depends on token count: same process gives 0.75 at T=50, 0.51 at T=800 (N=2000) **[own calc]**. Match T exactly |
| **Von Neumann / matrix entropy** | Same formula on the trace-normalised correlation or token Gram matrix; already used across LLM layers ([Skean et al. 2025](https://arxiv.org/abs/2502.02013v2)) | A few massive-activation dimensions dominate; report with and without them |
| **Participation ratio** | (Σλ)²/Σλ² per layer | Isotropic noise inflates it |
| **LZ (temporal, LZs)** | Per unit, binarise over t at its mean, LZ76 count × log₂T/T, average over units. This matches the [DMT code](https://github.com/timmer500/DMT_Imaging) | Falls with autocorrelation. Normalise by phase-randomised as well as shuffled surrogates |
| **LZ (spatial, LZc)** | Flatten the units × tokens binary matrix column-wise, compress, normalise by shuffle | *Depends on neuron order*, reported for spiking networks (arXiv 2612.27438, snippet only **[UNVERIFIED]**). Average over many random unit orders |
| **Coalition entropy (ACE/SCE)** | Shannon entropy over t of the binary pattern across ~8-10 randomly chosen heads or features; repeat over subsets | Needs T ≫ 2^k |
| **Multiscale sample entropy** | Coarse-grain each unit's token series at scales 1..s; SampEn(m=2, r=0.2σ). Short scale is the psychedelic-*specific* metric in fMRI | Needs ≥ 500 tokens |
| **Meta-state complexity / LEiDA** | k-means on H[ℓ,t,:] or on leading eigenvectors of windowed coupling; LZ of the label sequence, dwell times, transition-matrix entropy | Fit clusters on pooled conditions |
| **Within/between-network FC, modularity** | Correlate head-output norms ‖out_h(t)‖ over t; define communities on *baseline*, hold them fixed; within/between means, modularity Q | Communities refit per condition hide desegregation |
| **Global FC** | Mean of each unit's correlations with all others, with and without removing the mean signal | This is the GSR problem in miniature; report both |
| **DCC entropy, geodesic, degree entropy** | Run [CopBET](https://github.com/anders-s-olsen/CopBET) on (T × heads) arrays | DCC is in the `copbet_py` port but very slow for many regions; the separate Hopkins wrapper needs MATLAB |
| **Principal gradient compression** | Diffusion map on the baseline head × head affinity; Procrustes-align drug to baseline; range and variance of gradient 1. Label heads "sensory" vs "abstract" independently, e.g. by layer or probe | Early-late depth is only a rough unimodal-transmodal proxy |
| **Alpha power / spectrum** | FFT over token-time of head or feature activity; fit the 1/f exponent and peaks separately | Transformers have *no intrinsic oscillator*. Any peak reflects text periodicity; test the 1/f slope, do not claim "alpha" |
| **Travelling waves** | 2-D FFT of the layer × token activity map; compare the two diagonal quadrants against layer-shuffled surrogates, in dB | Within one pass, flow is strictly upward. "Backward" can only mean across-token influence |
| **Granger / transfer entropy, irreversibility** | TE from head i (t−1) to head j (t); forward vs time-reversed lagged correlation asymmetry ‖C(τ) − C(τ)ᵀ‖ | Prefer true causal patching: you can intervene, so do not settle for GC |
| **Effective connectivity** | Path patching: ablate edge i→j and measure KL change | Replaces DCM with ground truth |
| **PCI** | Fix context; inject a *small* impulse at (ℓ₀, t₀); response = H(drug, pulse) − H(drug, no pulse); threshold against null; LZ of layers × later tokens, source-entropy normalised | Pairing is essential. In sleeping-llm the unpaired version was confounded, and the corrected one *rose* as the model was destroyed. A strange PCI is not consciousness evidence |
| **LRTC / DFA, criticality** | DFA exponent of token-level surprisal and feature envelopes over ≥ 5k tokens; branching ratio or Lyapunov exponent across layers from Jacobians | Power-law text correlations may not need criticality ([arXiv 2610.24334](https://arxiv.org/pdf/2610.24334)) |
| **Control energy** | A = linearised layer map or head-coupling graph; states = centroids; E over a horizon T sweep | Always report ‖x₀ − x_f‖² beside it (section 5). If they match, you measured distance |
| **Energy landscape** | −log density of displacement size vs lag along the trajectory; or smallest steering norm that flips the output | The steering-norm version is cleaner and directly causal |
| **Connectome harmonics** | Graph Laplacian eigenvectors of a *weight-derived* head graph (e.g. OV-QK composition scores); project activity; energy per harmonic, repertoire entropy | The weight graph is the true structural connectome, so structure-function decoupling is computable exactly |
| **Turbulence** | Local Kuramoto order parameter over graph neighbourhoods using Hilbert phase | Phase is dubious without narrow-band rhythm. Low priority |
| **ΦID synergy/redundancy** | Pairwise ΦID on binarised head-norm series, lag 1 token, with [phyid](https://github.com/Imperial-MIND-lab/integrated-info-decomp), then [NuMIT](https://github.com/alberto-liardi/NuMIT) normalisation | Raw and normalised results have opposite signs in brains |
| **Fingerprinting** | Correlate coupling matrices across prompts/personas/seeds: self- minus other-similarity | Prediction: identifiability *rises* |
| **Context alignment** (Stoliker) | Learn low-dim embedding of H[ℓ,t]; decode context type from trajectories, drug vs baseline | **The best guard against mistaking noise for psychedelia** |

Baselines already exist for some of these. LLMs show a synergistic core in middle layers whose ablation is disproportionately disruptive ([Urbina-Rodriguez et al. 2026](https://arxiv.org/pdf/2601.06851)). An [independent reproduction](https://github.com/philkre/synergistic-cores) found that ablating the top 30% synergistic heads diverged output 2.6× (Gemma-3-4B) and 5.2× (Qwen3-4B-Base) more than random. The same reproduction found the *task-accuracy* effect of noising synergistic heads much weaker than in the paper (MATH-500: 4.4 points worse than random heads on average, significant against only one of three random draws), so do not assume a behavioural hub effect. Residual trajectories partly recover from perturbation ([Fernando & Guitchounts 2025](https://arxiv.org/pdf/2502.12131)), so a single-layer "dose" may be cancelled downstream. Measure recovery.

### C. Defining the "drug"

- **Receptor-map gain, not noise.** Deco's model multiplies neuronal gain by receptor density. The analogue is gᵤ = 1 + s·ρᵤ on selected units, with ρ a fixed "receptor map" concentrated in mid-to-late integrative heads or features, and s the dose.
- **Normalisation trap.** RMSNorm is scale-invariant, so uniformly scaling the whole residual stream is nearly invisible to the next block. Apply gain to *component outputs*, MLP pre-activations or attention logits.
- **Precision = inverse temperature.** Scaling attention logits by β < 1 at chosen layers is the closest formal analogue of reduced precision. Sampling temperature acts only at the readout and is the wrong locus.
- **Dose calibration.** Match conditions on mean KL(p_drug‖p_base) under teacher forcing, not on nominal strength.
- **Required controls:** norm- and KL-matched random directions; isotropic noise; sampling temperature alone; a "stimulant" control (e.g. a confidence or focus vector) mirroring methylphenidate; a prompted trip; an "antagonist" that cancels the effect; random-weight models.

### D. Experiment seeds

1. **Spontaneous-perturbational dissociation.** Find interventions that raise trajectory LZ while leaving paired PCI unchanged *and* preserving capability. Noise and damping are predicted to fail this triple test.
2. **REBUS vs oneirogen.** Use knowledge-conflict prompts. Fit log p = (1−w)·log p_prior + w·log p_context and track w with dose. REBUS predicts w rises; oneirogen/SEBUS predicts it falls; ALBUS predicts non-monotonicity.
3. **Two entropies.** Does activation entropy predict output entropy or w once KL is controlled? REBUS assumes a link that LLMs can break.
4. **Compound space.** Search for a "classical" regime (higher entropy, flatter landscape) and a "5-MeO" regime (low-dimensional, steep, content-poor). Test whether self-reference features collapse in both.
5. **Hub vs distributed.** Perturb a few synergistic heads (claustrum-like) versus the same KL spread widely (gain-like). Which yields desegregation?
6. **Context alignment.** Does any perturbation *increase* decodability of context from trajectories, as in humans? This would be the most surprising positive result.
7. **Task grounding.** Compare effect size under open-ended generation versus a constrained task. Brains show a smaller effect on task.
8. **Annealing for lasting change.** Fine-tune briefly while the perturbation is on, remove it, and compare with sober fine-tuning on escaping an entrenched bias. Without weight updates there is no after-effect to study.

### E. Where the analogy breaks

- **No resting dynamics.** A frozen transformer has no spontaneous activity, neuromodulator, oscillator or metabolism. "Entropy of spontaneous activity" has no strict referent.
- **No within-pass top-down flow.** Hierarchical predictive coding assumes reciprocal message passing. REBUS maps to prior-context arbitration, not to feedback connections.
- **No receptors.** Receptor maps must be invented, so mechanism does not transfer; only the *class* of perturbation (gain, precision) does.
- **No independent phenomenology.** Human work validates metrics against reports. LLM reports are confounded by trip-report training data: prompting alone moves standardised MEQ-30 from 0.05 to 0.75. Reports count only if they track the *injected dose* without textual cues.
- **Durability needs learning.** In-context effects end with the context.

**On the premise.** "Both are neural networks, so a drug analogue should transfer" is too strong. What transfers is a set of *measures and dissociations*, some computable more rigorously in LLMs than in brains (exact interventions, no vascular confound, unlimited repeats, known weights). Matching a brain signature would show shared perturbation geometry. It would not show experience, because the same signatures arise from stimulants, damage and noise.

## Repos, datasets and tools

All verified with `git ls-remote` on 2026-12-25. Licences are given only where seen.

**Neuroscience code**
- https://github.com/anders-s-olsen/CopBET: entropy metric toolbox (MATLAB, partial Python port); start here. The port expands NGSC as "geodesic spectral clustering", but Siegel's term is "normalized global spatial complexity".
- https://github.com/HopkinsPsychedelic/CopBET_Python: Python wrapper (GPL-3.0)
- https://github.com/singlesp/energy_landscape: LSD/psilocybin control-energy code
- https://github.com/singlesp/DMT_NCT: time-resolved DMT control energy
- https://github.com/LindenParkesLab/nctpy: network control theory in Python (MIT)
- https://github.com/timmer500/DMT_Imaging: DMT EEG-fMRI scripts plus parcellated data
- https://github.com/razilab/psiconnect: PsiConnect analysis code
- https://github.com/artipago/Travelling-waves-EEG-2.0: travelling-wave quantification (CC0)
- https://github.com/juanitacabral/LEiDA_Psilocybin: state-dynamics code
- https://github.com/eamico/Psilocybin_fingerprints: connectome fingerprinting (MIT)
- https://github.com/HopkinsPsychedelic/connectome_harmonic_core: connectome harmonics pipeline
- https://github.com/renzocom/PCIst: fast PCI variant (GPL-3.0)
- https://github.com/Imperial-MIND-lab/integrated-info-decomp: ΦID in Python (BSD-3)
- https://github.com/alberto-liardi/NuMIT: null-model normalisation (BSD-3)
- https://github.com/MICA-MNI/BrainSpace: gradients
- https://github.com/raphaelvallat/antropy, https://github.com/CSchoel/nolds, https://github.com/fooof-tools/fooof: entropy, DFA, 1/f fitting

**Datasets (CC0; the ds006072 `LICENSE` file says PDDL while its `dataset_description.json` says CC0)**
- https://github.com/OpenNeuroDatasets/ds006110: PsiConnect, 62 people, fMRI + EEG, half given 8 weeks of meditation training; data paper [Novelli et al., Sci Data 2026](https://doi.org/10.1038/s41597-026-07312-1)
- https://github.com/OpenNeuroDatasets/ds006072: Siegel precision mapping
- https://github.com/OpenNeuroDatasets/ds003059: LSD, 15 people

**LLM side**
- https://github.com/philkre/synergistic-cores and https://github.com/marimeireles/rep-synergy-llm: reproductions of the synergistic core
- https://github.com/epilefelipe/sleeping-llm: lesion and PCI harness (MIT); its public self-retraction is required reading
- https://github.com/cneckar/neuromod-llm-poc (MIT): psychedelic and stimulant "packs" (steering, sampling, attention), placebo and random-direction controls, attention-entropy telemetry. Read before claiming any LLM drug-analogue novelty; report 12 in this folder lists serious design flaws
- https://github.com/nhasseilyas2-jpg/LLM-Drug: runtime perturbation in llama.cpp with drug-class names including hallucinogen and stimulant, dose sweeps, placebo and noise-floor arms; metrics are output-only
- https://github.com/UKGovernmentBEIS/llm-self-steering: self-administered steering vectors including psychedelic and stimulant ones
- https://github.com/colinbredenberg/oneirogen-hypothesis: code for the Wake-Sleep oneirogen model
- https://github.com/teddy4445/can_llm_get_high: prompted-trip study (MIT); prompting only
- https://github.com/l0d0v1c/psychedelicLLM: activation noise, rotation and shuffling on a 3B model, citing EBH. Closest prior attempt, but its "hidden-state entropy" is a softmax over raw activations, which is not a brain-entropy analogue, and I saw no matched controls
- https://github.com/smilinTux/sktrip (GPL-3.0) and https://github.com/RevivedSoul37/AI-psycadelics: sampler/prompt "dosing", not research-grade
- https://github.com/TransformerLensOrg/TransformerLens, https://github.com/ndif-team/nnsight: intervention libraries

## Open questions / gaps nobody has filled (as of Dec 2026)

Absence claims reflect my searches, not an exhaustive review.

1. No controlled study found applying the brain-entropy battery to LLM activations under a dose-calibrated, receptor-map-like perturbation. Related work does exist (LLM drug-analogue repositories with some internal telemetry), so claim only the battery plus calibration plus controls.
2. No LLM test of the spontaneous-vs-perturbational complexity dissociation.
3. No head-to-head REBUS vs oneirogen/SEBUS test in *any* system where priors and evidence are both known exactly.
4. ~~No active-comparator ("stimulant") control in LLM altered-state work.~~ **False.** [neuromod-llm-poc](https://github.com/cneckar/neuromod-llm-poc) runs amphetamine, cocaine, methylphenidate and caffeine packs beside psychedelic ones, and [LLM-Drug](https://github.com/nhasseilyas2-jpg/LLM-Drug) has a stimulant arm. What I did not find is a stimulant comparator *matched on KL divergence* and compared on internal-state metrics.
5. No validated PCI-like measure for transformers. The one transformer attempt I found (sleeping-llm) withdrew its integration/consciousness interpretation. A separate AI-agent adaptation (PCI-A, [arXiv 2512.19155](https://arxiv.org/html/2512.19155)) itself warns that unstructured dynamics can inflate Lempel-Ziv complexity.
6. In humans: no pooled EEG-entropy meta-analysis, no adequately powered high-dose test of prior weighting, and no resolution of the forward-wave vs ascending-propagation conflict.
7. Whether control-energy flattening survives controlling for centroid distance.
8. Whether context alignment and entropy increases are the same effect measured differently.

## Sources

**Theory**
- REBUS 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC6588209
- Entropic brain revisited 2018: https://www.researchgate.net/publication/323842189_The_entropic_brain_-_Revisited
- Entropic brain today 2026: https://pmc.ncbi.nlm.nih.gov/articles/PMC13634631
- ALBUS 2025: https://academic.oup.com/nc/article/2025/1/niae038/8011394
- REBAS 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11779827/
- CCC / circuit models 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9014750
- Canalization 2023: https://www.pubmed.gov/36584883/
- Deep CANAL 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC10965250
- Neural annealing: https://www.lesswrong.com/posts/zcYJBTGYtcftxefz9/neural-annealing-toward-a-neural-theory-of-everything
- Oneirogen: https://elifesciences.org/articles/105968
- Complex brain 2026: https://arxiv.org/abs/2605.16146
- Papo 2016: https://pmc.ncbi.nlm.nih.gov/articles/PMC5004455
- Rankaduwa & Owen 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC10072236
- False insights 2024: https://www.nature.com/articles/s44271-024-00120-6

**Connectivity, hierarchy, direction**
- Girn 2026: https://www.nature.com/articles/s41591-026-04287-9
- Shinozuka meta-analysis: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11618481/ ; correction: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12615698/
- Siegel 2024: https://www.nature.com/articles/s41586-024-07624-5
- Stoliker 2026: https://www.nature.com/articles/s41586-026-10910-z ; preprint: https://www.biorxiv.org/content/10.1101/2025.03.09.642197v3
- Carhart-Harris 2016: https://pmc.ncbi.nlm.nih.gov/articles/PMC4855588
- Tagliazucchi 2016: https://www.repository.cam.ac.uk/bitstream/1810/253667/1/Tagliazucchi%20et%20al%202016%20Current%20Biology.pdf
- Preller 2018: https://elifesciences.org/articles/35082 ; Preller 2019: https://pmc.ncbi.nlm.nih.gov/articles/PMC6377471
- Avram 2024: https://www.nature.com/articles/s41380-024-02734-y
- Tolle 2024: https://infoscience.epfl.ch/handle/20.500.14299/206564
- Girn 2022: https://www.biorxiv.org/content/10.1101/2020.05.01.072314v1.full.pdf
- Timmermann 2023: https://pmc.ncbi.nlm.nih.gov/articles/pmid/36940333
- Alamia 2020: https://elifesciences.org/articles/59784
- Brain waves across states 2026: https://www.biorxiv.org/content/10.64898/2026.05.27.728182v1.full
- DMN propagations 2026: https://www.pnas.org/doi/10.1073/pnas.2522000123
- Barnett 2020: https://www.biorxiv.org/content/10.1101/703660v1.full.pdf
- Shinozuka 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12319965/
- Claustrum 2020: https://doaj.org/article/a185df65b7024a458d73a929fe1097a6 ; 2025 EC: https://www.biorxiv.org/content/10.1101/2025.09.07.674759.full.pdf ; 5-HT1B: https://pubmed.ncbi.nlm.nih.gov/40830107/
- DMN review: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10032309/

**Entropy, oscillations, criticality**
- McCulloch 2026: https://www.nature.com/articles/s41467-026-74215-5 ; preprint: https://www.medrxiv.org/content/10.1101/2023.07.03.23292164.full.pdf
- Psychedelics vs stimulants 2026: https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1
- Schartner 2017: https://pmc.ncbi.nlm.nih.gov/articles/PMC5396066
- Muthukumaraswamy 2013: https://pmc.ncbi.nlm.nih.gov/articles/PMC6864083
- Timmermann 2019: https://www.nature.com/articles/s41598-019-51974-4
- Subramani 2026: https://www.nature.com/articles/s42003-026-10629-7
- Mediano 2024: https://pmc.ncbi.nlm.nih.gov/articles/PMC10853937
- Ort 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373
- Martin et al.: https://www.biorxiv.org/content/10.1101/2025.10.20.683366.full.pdf
- Girn 2023 complex systems: https://www.imera.fr/wp-content/uploads/2025/02/girn_2023_complex-systems-theory-psychedelics.pdf
- Irrmischer 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12809620/

**Landscape, harmonics, models, information**
- Singleton 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC9530221 ; 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12008288/
- Blackburne 2025: https://www.cell.com/cell-reports/fulltext/S2211-1247(25)00811-3
- Timmermann 2025 (5-MeO-DMT): https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12010161/
- Vohryzek 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12518839/
- Luppi 2023: https://www.nature.com/articles/s42003-023-04474-1
- Cruzat 2022: https://pmc.ncbi.nlm.nih.gov/articles/PMC11117113
- Deco 2018: https://core.ac.uk/download/185627841.pdf
- Kringelbach 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7196827
- Herzog 2023: https://link.springer.com/article/10.1038/s41598-023-32649-7
- Piccinini 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11897362/
- Liardi 2025: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12614810/
- ΦID five compounds 2026: https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full

**Behaviour, lasting change, confounds**
- Kanen 2022: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10600934/
- Jaeckel 2026: https://academic.oup.com/nc/article/2026/1/niag050/8767333
- Lyons 2026: https://www.nature.com/articles/s41467-026-71962-3
- Barrett 2020: https://pmc.ncbi.nlm.nih.gov/articles/PMC7010702
- Doss 2021: https://doaj.org/article/86a0e8c36d244f1fa71b11da3c3a46b2
- Daws 2022: https://www.nature.com/articles/s41591-022-01744-z
- Neurovascular 2025: https://www.nature.com/articles/s41593-025-02069-z ; 2026: https://www.biorxiv.org/content/10.64898/2026.10.09.758082v1.full
- Depression imaging appraisal 2025: https://www.sciencedirect.com/science/article/pii/S016503272501777X
- PsiConnect data paper 2026: https://doi.org/10.1038/s41597-026-07312-1
- Secondary: https://studyfinds.com/psychedelics-same-brain-pattern/ ; https://www.inverse.com/article/54359-hallucination-neuron-visual-cortex ; https://www.vice.com/en/article/inside-the-dispute-over-a-high-profile-psychedelic-study

**LLM side**
- Synergistic core 2026: https://arxiv.org/pdf/2601.06851
- Transformer dynamics 2025: https://arxiv.org/pdf/2502.12131
- Layer by Layer 2025: https://arxiv.org/abs/2502.02013v2
- Phase transition: https://arxiv.org/pdf/2406.05335 ; counterpoint: https://arxiv.org/pdf/2610.24334
- Can LLMs Get High? 2026: https://www.researchsquare.com/article/rs-8682370/v1

## Verification log (independent fact-check)

Checked 2026-12-25. **Coverage is limited.** The web-search budget was already used up, and publisher, PMC, arXiv and medRxiv hosts did not resolve. Only GitHub was reachable, so claims were checked against cloned repositories and dataset records. Claims resting on papers alone are **not** verified and have not been independently confirmed by this pass. The search for missed 2025-2026 work covered repositories named in sibling reports only, so no gap claim here has had a full counter-example search.

All 28 GitHub URLs in the original report answered `git ls-remote`; none were removed.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | Singleton LSD/psilocybin scripts use T = 0.001 | Confirmed (published figures' horizon still unchecked); added that DMT code uses T = 1 | https://github.com/singlesp/energy_landscape , https://github.com/singlesp/DMT_NCT |
| 2 | Short-horizon control energy ≈ squared distance | Confirmed: r = 1.00 / 0.97 / 0.52 at T = 0.001 / 1 / 3 on the released connectome (own recheck; synthetic figure of 0.81 at T = 1 not reproduced) | https://github.com/singlesp/energy_landscape |
| 3 | No active-comparator control in LLM work | **Corrected: false** | https://github.com/cneckar/neuromod-llm-poc , https://github.com/nhasseilyas2-jpg/LLM-Drug |
| 4 | Only one hobby activation-level project (TL;DR, gap 1) | **Corrected**: understated prior art | same, plus https://github.com/UKGovernmentBEIS/llm-self-steering |
| 5 | CopBET Python port lacks DCC entropy | **Corrected**: `CopBET_DCC_entropy.py` is present | https://github.com/anders-s-olsen/CopBET |
| 6 | All three datasets are CC0 | Corrected in part: ds006072 carries both PDDL and CC0 labels | https://github.com/OpenNeuroDatasets/ds006072 |
| 7 | Synergistic-head ablation 2.6× / 5.2× random | Confirmed; added the weak task-accuracy replication | https://github.com/philkre/synergistic-cores |
| 8 | sleeping-llm: Spearman −0.97, PCI rises, interpretation retracted | Confirmed | https://github.com/epilefelipe/sleeping-llm/blob/main/docs/METRIC_REFRAME.md |
| 9 | Prompted-trip MEQ-30 0.046 vs 0.748 | Confirmed from the repo's data notes (0.748 is pooled across psychedelic prompts); preprint page not reached | https://github.com/teddy4445/can_llm_get_high |
| 10 | psychedelicLLM hidden-state entropy is a softmax over activations | Confirmed | https://github.com/l0d0v1c/psychedelicLLM |
| 11 | DMT EEG-fMRI: 15 of 20 survived motion correction; LZs code binarises at the mean | Confirmed | https://github.com/timmer500/DMT_Imaging |
| 12 | Stoliker et al. in Nature 2026; 62 people, 19 mg, four conditions, fMRI + EEG | Confirmed from the dataset record. Result (context organisation scaling with self-dissolution) not verified | https://github.com/OpenNeuroDatasets/ds006110 |
| 13 | Siegel: 7 adults, methylphenidate comparator, 4 re-dosed | Design confirmed; the ">3×" effect not verified | https://github.com/OpenNeuroDatasets/ds006072 |
| 14 | ds003059: 15 usable after four motion exclusions | Confirmed (a fifth person did not finish scanning) | https://github.com/OpenNeuroDatasets/ds003059 |
| 15 | Girn 2026 mega-analysis: design, per-drug n, findings | Could not verify | https://www.nature.com/articles/s41591-026-04287-9 (unreachable) |
| 16 | McCulloch 2026: 5 of 14 entropy metrics | Could not verify | https://www.nature.com/articles/s41467-026-74215-5 (unreachable) |
| 17 | Ort 2023: PCI unchanged, LZ up, N = 22 | Could not verify | https://pmc.ncbi.nlm.nih.gov/articles/PMC10149373 (unreachable) |
| 18 | Psychedelic-specific vs stimulant-shared metrics (N = 79) | Could not verify | https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1 (unreachable) |
| 19 | [UNVERIFIED] arXiv 2612.27438 on LZ and neuron ordering | Could not verify; do not cite until read (the advice to average over unit orders stands on its own) | https://arxiv.org/abs/2612.27438 (unreachable) |
| 20 | [UNVERIFIED] Atasoy et al. 2017 harmonics original | Could not verify | none |
| 21 | NGSC token-count example 0.75 → 0.51 [own calc] | Could not verify: the generating process is not specified. The general T-dependence is why T should be matched | none |
| 22 | Gaps 2, 3, 6, 7, 8 (nobody has done this) | Could not verify by search. No counter-example in the repositories or sibling reports examined | reports 11 and 12 in this folder |

Also not checked: every other paper-based number in this report. Report 11 in this folder cites a *Scientific Reports* 2026 version of the Martin, Cofré & Destexhe model (https://www.nature.com/articles/s41598-026-67805-2), which this report cites only as a preprint; that page was not reached.
