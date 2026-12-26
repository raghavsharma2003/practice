# Psychedelic Pharmacology and Cellular/Circuit Mechanisms

*Domain report 07 of 16 · compiled 2026-12-25 · all claims carry inline citations; unconfirmed items are marked [UNVERIFIED]*

---

## TL;DR

1. **The receptor story is actively unsettled, not settled.** As of late 2026 the field cannot agree on which 5-HT2A transducer carries the hallucinogenic signal. Wallach et al. (2023) argued a *threshold of Gq efficacy* predicts psychedelic potential and β-arrestin does not; a 2025/26 *Nature* paper argues non-canonical **Gi** signalling is *necessary*; Moliner et al. (2023) argue direct **TrkB** binding is the plasticity mechanism and is 5-HT2A-independent. These are mutually hard to reconcile.
2. **Compartment matters more than ligand identity.** Vargas et al. (2023, *Science*) showed psychedelic-induced plasticity requires *intracellular* (Golgi-resident) 5-HT2A, and that **lipophilicity predicted psychoplastogenicity better than 5-HT2A activation did** — serotonin itself becomes a psychoplastogen if given membrane access.
3. **LSD's long trip is partly a kinetic lid.** An extracellular-loop "lid" slows LSD dissociation; [³H]-LSD residence time at wild-type 5-HT2A ≈ **221 min** (k_off 0.005 min⁻¹), collapsing to ≈50 min with an L229A mutation — while plasma t½ is only ~2.6–3.6 h and DMT's is **9–12 min**.
4. **Cell-type specificity is the biggest 2025 result.** Shao et al. (2025, *Nature*) showed psilocybin grows spines on both PT and IT pyramidal cells, but only **PT (subcortical-projecting) neurons** show acute Ca²⁺/spiking increases, and silencing PT — not IT — abolishes the behavioural effect.
5. **The dendritic effect is brain-state-gated.** A 2026 preprint from the same lab reports psilocybin raises apical-tuft Ca²⁺ event rates **only during quiet wakefulness**, abolished by cell-type-specific 5-HT2A deletion but *not* by 5-HT1A knockout.
6. **Inhibition is re-balanced along the somato-dendritic axis**: psilocybin lowers SST (dendrite-targeting) interneuron firing via **5-HT1A** and raises PV (soma-targeting) firing — dendritic disinhibition plus somatic clamping (2026 preprint).
7. **The code changes more than the rate.** Brain-wide Neuropixels (46,360 units, 35 mice) found psilocybin bidirectionally reconfigured **burst firing** — up in thalamic reticular and anterior nuclei, down in geniculate and hippocampus — with *no significant thalamic firing-rate change*; ketanserin abolished most of it.
8. **The cleanest computational anchor in the human literature is divisive normalization.** Psilocybin reduced **surround suppression** in V1–V3 (7T fMRI, reduced activation constant *b*) and strengthened the Ebbinghaus illusion, with no performance change (Aqil et al., 2025, *Nat Commun*).
9. **Representations become less stable, not replaced.** Psilocybin reduced place specificity, trial-to-trial stability and inter-neuronal correlation in retrosplenial cortex (ketanserin-blocked), and in V1 collapsed change-detection to chance while **image-identity coding was largely retained**.
10. **Whether the trip is needed is still open in humans.** Tabernanthalog and 2-Br-LSD produce 5-HT2A-dependent plasticity without head-twitch; a 2025 *Nat Neurosci* paper shows TAB does it *without proximate immediate-early-gene activation*. No non-hallucinogenic psychoplastogen has yet shown psilocybin-scale clinical benefit in humans.
11. **Dose–response has a floor and a ceiling.** Psilocybin 5-HT2A occupancy reached 72%; occupancy vs subjective intensity R² ≈ 0.8; below **~15% occupancy no perceptual effects** occur. LSD subjective effects begin at 25 µg with a ceiling for "good drug effects" at 100 µg.
12. **Complexity/entropy as *the* signature is weakening.** LZ complexity rose robustly under LSD/psilocybin/ketamine (MEG) and DMT (EEG, t(11)=8.09), but the best dose-resolved DMT study (2025/26) found LZ gave the **weakest** associations with phenomenology.

---

## Findings

### 1. 5-HT2A transducer biology: three competing mechanisms

**Gq-threshold account.** Wallach et al., *Nature Communications* 14:8221 (2023) built 5-HT2A-selective ligands spanning Gq efficacies, including β-arrestin-biased agonists, and reported that **"a threshold level of 5-HT2A-Gq efficacy and not β-arrestin recruitment is associated with psychedelic potential"** using head-twitch response (HTR) in male mice. Their β-arrestin-biased agonists *blocked* psychedelic effects and induced receptor downregulation and tachyphylaxis — an antipsychotic-like profile. The scaffold began from 25N; 25N-NB retained potent 5-HT2C activity (EC₅₀ = 8.3 nM), yielding only ~4-fold 5-HT2A selectivity (https://www.nature.com/articles/s41467-023-44016-1). Independent support: a 2025 *Translational Psychiatry* study found psilocin's excitation of layer-V mPFC 5-HT2A neurons is **Gαq-dependent** (https://www.nature.com/articles/s41398-025-03611-0).

**Gi account (direct challenge).** "Psychedelics elicit their effects by 5-HT2A receptor-mediated Gi signalling" (*Nature*, 2025/26; DOI 10.1038/s41586-025-10061-7) presents **five cryo-EM structures of 5-HT2AR–Gi/Gq complexes** with psychedelics and non-hallucinogenic analogues (nHAs), and concludes that non-canonical **Gi** signalling is necessary for hallucinogenic effect, with a specific nHA–receptor contact driving the bias; they then structure-designed a Gq-biased agonist (https://www.nature.com/articles/s41586-025-10061-7). This is in direct tension with the Gq-threshold claim and the long-standing textbook framing of 5-HT2A as Gq-coupled. The 2025 *Translational Psychiatry* paper explicitly calls the Gi reports "inconsistent" with the Gq-coupling literature.

**TrkB account.** Moliner et al., *Nature Neuroscience* (2023) report LSD and psilocin **bind TrkB directly with affinities ~1,000-fold higher than other antidepressants**, at a transmembrane site partly overlapping (but distinct from) the fluoxetine site, and that plasticity and antidepressant-like effects in mice depend on TrkB binding **independently of 5-HT2A activation** (https://pubmed.ncbi.nlm.nih.gov/37280397/). The authors themselves flag that microscale-thermophoresis potencies were far lower than in other binding assays, possibly from lysate interference. **I found no independent replication and no published rebuttal or erratum** — this is a high-impact claim resting largely on one lab. A 2026 *Molecular Psychiatry* paper attempts integration ("Integrated 5-HT2A–TrkB and G protein signaling in serotonergic psychedelic responses", https://www.nature.com/articles/s41380-026-03746-6), reporting that lactate responses show a **ligand- and endpoint-dependent** contribution of both pathways.

**Structural pharmacology.** A 2025 *Nature Communications* study resolved **seven cryo-EM structures** of 5-HT2AR with 5-HT, psilocin, DMT, mescaline, BOL (2-Br-LSD), LSD and the β-arrestin2-biased RS130-180, previously-unknown molecular determinants of biased signalling and partial agonism (https://www.nature.com/articles/s41467-025-57956-7). Note the 5-HT2A–LSD complex was originally solved by **X-ray**, not cryo-EM; the 2017 lid work was on 5-HT2B (Wacker et al., *Cell* 2017, https://pmc.ncbi.nlm.nih.gov/articles/PMC5289311).

### 2. Residence time, kinetics and duration

The Wacker 2017 "lid" model: extracellular loop 2 folds over the orthosteric pocket and dramatically slows LSD dissociation. Reported kinetics: **[³H]-LSD at wild-type 5-HT2A, k_off = 0.005 ± 0.001 min⁻¹ → residence time ≈ 221 min**; the L229A mutation cut this to **≈50 min**; 5-HT2B residence at 37 °C ≈ 46 min (https://pmc.ncbi.nlm.nih.gov/articles/PMC5289311). Pharmacokinetics are only part of the duration story: oral LSD C_max 1.3 and 3.1 ng/mL at 100 and 200 µg, t_max ≈ 1.4–1.5 h, plasma **t½ 2.6 h** with dose-proportional first-order elimination to 12 h (Dolder et al., *Clin Pharmacokinet* 2017, https://link.springer.com/article/10.1007/s40262-017-0513-9); an earlier study reported t½ 3.6 ± 0.9 h with terminal t½ 8.9 ± 5.9 h (https://pubmed.ncbi.nlm.nih.gov/26108222/). IV DMT is cleared with **elimination t½ 9–12 min** across 9–21.5 mg, rapidly metabolised by MAO-A. So the ~100× difference in subjective duration (minutes vs ~12 h) is driven by a combination of elimination kinetics *and* receptor residence, with residence contributing an effect not visible in plasma curves.

### 3. Cortical layer 5, apical dendrites and gain

Classic result: 5-HT acting via 5-HT2A increases spontaneous EPSCs in layer-V prefrontal pyramidal cells; the increase was supported by strontium (indicating **asynchronous glutamate release**) and blocked by a selective 5-HT2A antagonist, with the authors proposing excess asynchronous transmission contributes to hallucinogenic effects (*Brain Research* 1999, https://pubmed.ncbi.nlm.nih.gov/10216183/). 5-HT2A is densely expressed on **apical dendrites of layer-5 pyramidal neurons** in medial frontal cortex (Aghajanian & Marek 1997, as cited in https://pmc.ncbi.nlm.nih.gov/articles/PMC8376772). Laminar mapping in mouse: the largest 5-HT2A population is **layer V pyramidal cells of anterior cortex**, then GABAergic interneurons of middle layers, then subplate/L6b, with a diffuse band over layer Va (Weber & Andrade 2010, *Front Neurosci*, https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2010.00036/full). In humans, **transmodal (association) cortex is especially 5-HT2A-rich**, aligning the receptor with the top of the cortical hierarchy.

This intersects directly with **Dendritic Integration Theory** (Aru, Suzuki & Larkum, *Trends Cogn Sci* 2020) and the **shallow brain hypothesis** (Suzuki, Pennartz & Aru, *Nat Rev Neurosci* 2023): L5 pyramidal neurons have an apical integration zone whose depolarization, above threshold, **multiplicatively amplifies** the cell's response to basal (feedforward) input — "apical amplification." Anaesthesia, absence epilepsy and slow-wave sleep all decouple apical from somatic compartments. A 2025 preprint from Suzuki & Aru measures field potentials along apical dendrites in awake vs anaesthetised states to probe dendro-somatic coupling (https://arxiv.org/pdf/2506.20164v1). The obvious prediction — that psychedelics *increase* apical-somatic coupling — has still not been directly tested in a behaving animal.

What *has* been shown:
- **Shao et al., *Nature* 642:411–420 (2025):** one psilocybin dose increases spine density in both PT and IT pyramidal cells of medial frontal cortex, but only **PT neurons** show acutely increased synaptic Ca²⁺ transients and firing; silencing PT neurons eliminates psilocybin's amelioration of stress-related phenotypes while silencing IT has no detectable effect; PT-specific 5-HT2A deletion abolishes the structural remodelling (https://www.nature.com/articles/s41586-025-08813-6; publisher correction https://www.nature.com/articles/s41586-025-09671-y).
- **Savalia et al., bioRxiv 2026:** psilocybin transiently raises **apical dendritic tuft** Ca²⁺ event rates on a time course paralleling brain pharmacokinetics; the effect occurs **selectively during quiet wakefulness** and is abolished by cell-type-specific 5-HT2A deletion but **not** by 5-HT1A knockout (https://www.biorxiv.org/content/10.64898/2026.07.16.738983v1.full). *Preprint, not peer reviewed.*
- **Davoudian et al., bioRxiv 2026:** psilocybin lowers SST-interneuron firing (5-HT1A-dependent) and raises PV-interneuron firing in frontal cortex; deleting 5-HT1A from SST interneurons impairs psilocybin's long-term behavioural effects. The proposed model is reduced **dendritic** inhibition plus increased **perisomatic** inhibition (https://www.biorxiv.org/content/10.64898/2026.04.16.718963v1.full; https://pubmed.ncbi.nlm.nih.gov/42039555/). *Preprint.*

A 2025 systematic review of 23 in vitro and 26 in vivo electrophysiology studies (Hidalgo Jiménez, Kaup & Aru, bioRxiv, https://www.biorxiv.org/content/10.1101/2025.07.05.663289) summarises 5-HT2A activation as *downregulating* excitatory currents and firing rates in many neurons while *enhancing* glutamate release and activating a subset of projection fibres — i.e. the net effect is heterogeneous and cell-type-dependent, not a uniform excitation. One study reports 65% of recorded neurons inhibited and 8% excited [partly UNVERIFIED — figure retrieved via secondary summary of https://www.nature.com/articles/s42003-023-05093-6].

### 4. Thalamic gating, claustrum and large-scale circuits

**Thalamic filter / CSTC.** Geyer & Vollenweider's cortico-striato-thalamo-cortical model holds that psychedelics cause gating deficits by opening the thalamic filter. Direct human test: Preller et al. (*PNAS* 2019) found LSD produced a diminished influence of striatum on thalamus consistent with an "open" filter — but notably **independent of 5-HT2A receptor activation** in their effective-connectivity analysis (https://discovery-pp.ucl.ac.uk/id/eprint/10067240/1/1815129116.full.pdf). Doss et al. (*Brain* 145:441, 2022) compare CSTC, REBUS and a cortico-claustro-cortical model, identifying gaps in each (https://academic.oup.com/brain/article-abstract/145/2/441/6460325). I found **no 2024–2026 study that directly refutes CSTC**.

**New single-unit evidence for thalamic reconfiguration.** Momi et al. (bioRxiv 2026, *preprint*) recorded **46,360 single units from 35 mice** with simultaneous multi-region Neuropixels plus EEG, pupillometry and locomotion. Psilocybin **bidirectionally reconfigured burst firing**: up in thalamic reticular and anterior nuclei, down in sensory geniculate nuclei and hippocampus — while **firing rates in thalamus did not change significantly in any group**. Most burst effects were abolished by ketanserin (https://pmc.ncbi.nlm.nih.gov/articles/PMC13622414; https://pubmed.ncbi.nlm.nih.gov/42818490/). This is the strongest recent evidence that the psychedelic state is a change in *coding format* rather than activity level, and it specifically implicates the **thalamic reticular nucleus** — the canonical attentional gate.

**Claustrum.** Barrett et al. (*NeuroImage* 218:116980, 2020) found psilocybin significantly decreased both the amplitude of low-frequency fluctuations and BOLD signal variance in left and right claustrum, with effects specific to claustrum relative to flanking insula and putamen; press coverage cites a 15–30% reduction [the percentage is from the Johns Hopkins release, not the abstract — treat as UNVERIFIED] (https://doaj.org/article/a185df65b7024a458d73a929fe1097a6; https://www.hopkinsmedicine.org/news/newsroom/news-releases/2020/06/research-story-tip-psychedelic-drug-psilocybin-tamps-down-brains-ego-center). Separately, salvinorin A's claustrum hypothesis (Stiefel et al., *Front Integr Neurosci* 2014) rests on KOR density: the claustrum was **the only brain region in which nearly all cells were labelled** with dense-to-very-dense KOR labelling, supporting earlier onset and stronger inhibition there at low drug concentrations (https://www.frontiersin.org/journals/integrative-neuroscience/articles/10.3389/fnint.2014.00020/full). KOR activation downregulates N-type Ca²⁺ currents, reducing presynaptic Ca²⁺ influx and hence both excitatory and inhibitory release — a *release-probability* reduction, mechanistically opposite to 5-HT2A's asynchronous-release increase. Rat PET: 0.60 mg/kg salvinorin A produced a **40–49% decrease in KOR BP_ND persisting 2.5 h**, long after drug clearance (https://link.springer.com/10.1038/npp.2015.159).

**Brain-wide anatomical rewiring.** Jiang et al., *Cell* 189:659–675 (2026; online Dec 2025; DOI 10.1016/j.cell.2025.11.009) used Cre-dependent AAV helper + rabies monosynaptic tracing after psilocybin 1 mg/kg i.p. Psilocybin **strengthened cortical inputs from sensory areas and weakened inputs into cortico-cortical recurrent loops**, in a network-specific manner; silencing a presynaptic region during dosing disrupted the rewiring, establishing **activity dependence** (preprint: https://www.biorxiv.org/content/10.1101/2025.08.06.668927.full.pdf). Inputs were normalised as proportions with no significant baseline group differences; a secondary summary reports n = 9 psilocybin vs 8 saline [UNVERIFIED].

**Human macroscale.** Siegel et al., *Nature* 632 (2024): with ~18 MRI visits per subject, 25 mg psilocybin caused acute functional-connectivity change **>3× larger than methylphenidate**, largest in the **default mode network** (spin test p < 0.001), driven by desynchronization across spatial scales that dissolved network distinctions; the mean change in brain organisation was **as large as the differences in brain organisation between different people**, and anterior-hippocampus–DMN decoupling persisted for weeks (https://link.springer.com/10.1038/s41586-024-07624-5).

### 5. Representational geometry: what actually changes

- **Surround suppression / divisive normalization.** Aqil et al., *Nat Commun* 16:10271 (2025): 7T fMRI + psychophysics. Psilocybin **reduced surround suppression in V1, V2 and V3**, operationalised as a significant decrease in the model's **activation constant *b***, and strengthened the Ebbinghaus illusion — *without* changes in task performance. The authors propose altered contextual computation as a general psychedelic mechanism (https://www.nature.com/articles/s41467-025-65150-y).
- **Spatial coding destabilisation.** Ivan et al., *Eur J Neurosci* 60:6395–6407 (2024): in head-fixed mice on a treadmill, psilocybin reduced place specificity of retrosplenial neurons, reduced trial-to-trial stability of place-related activity, and reduced functional correlation among simultaneously recorded neurons — **all blocked by ketanserin** (https://onlinelibrary.wiley.com/doi/10.1111/ejn.16558).
- **Change detection collapses while identity coding survives.** Allen Institute OpenScope, bioRxiv Aug 2026 (*preprint*): psilocybin 1 mg/kg drove visual change-detection performance **to chance** with motor behaviour preserved; layer-5 activity dropped modestly with strongest effects in **SST interneurons**; **image-identity coding was largely retained**; a **4-Hz oscillation** was added to visual responses; and image *repeats* came to recruit neurons normally tuned to actual *changes*, pushing population activity toward the "change" pattern — interpreted as internally generated surprise (https://www.biorxiv.org/content/10.64898/2026.08.21.745777v1.full).
- **Oscillatory signature.** A 5-HT2A agonist increased spontaneous and visually evoked **5-Hz oscillations** in V1 and retrosplenial cortex in awake mice using cortex-wide widefield voltage imaging (*Communications Biology* 2025, https://www.nature.com/articles/s42003-025-09492-9).
- **Sensory cortex gain.** Psilocybin decreased neural responsiveness and increased functional connectivity while preserving pure-tone frequency selectivity in mouse auditory cortex, shifting the balance of **intrinsic vs stimulus-driven** influences (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11383378/).
- **Signal diversity.** Schartner et al. (*Sci Rep* 2017) found increased Lempel–Ziv signal diversity under psilocybin, LSD and ketamine in resting MEG, most pronounced for single-channel LZ (https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5396066/). Timmermann et al. (*Sci Rep* 2019) found LZs significantly increased under IV DMT, **t(11) = 8.09, cluster p = 2.67 × 10⁻⁴**, N = 12 (https://www.nature.com/articles/s41598-019-51974-4). **But** a dose-resolved DMT study found LZ complexity "previously hailed as a robust correlate of subjective experiences… yielded the weakest associations" (https://pubmed.ncbi.nlm.nih.gov/41468116/).
- **E/I proxies are shaky.** The aperiodic (1/f) EEG exponent is widely used as an E/I proxy (steeper = more inhibition). Ketamine significantly altered spectral slope and offset in a mismatch-negativity paradigm while psilocybin did not, and both reduced alpha power (https://link.springer.com/article/10.1007/s00213-025-06952-2). A 2026 study found a **trend toward a *steeper*** post-dose slope under psilocybin (p = 0.066), explicitly contrary to the expected acute flattening (https://journals.sagepub.com/doi/10.1177/02698811261464991). Recent work also argues the slope is an inconsistent E/I measure dependent on neuronal conductance leakage.

### 6. Psychoplastogens, critical periods and the "is the trip necessary" question

**Structural plasticity.** Ly et al., *Cell Reports* 23:3170–3182 (2018): LSD, DMT and DOI increase dendritic arbor complexity, promote spine growth and stimulate synapse formation in vitro and in vivo via **TrkB, mTOR and 5-HT2A**; effects on *primary dendrite number* were limited and longest-dendrite length unchanged; **noribogaine but not ibogaine** promoted structural plasticity; blocking BDNF signalling abolished neurite growth (https://pubmed.ncbi.nlm.nih.gov/29898390/). Shao et al., *Neuron* 109:2535–2544 (2021): single-dose psilocybin produced ~**10% increase** in spine density and increased spine head width on L5 apical dendrites in mouse medial frontal cortex, persisting **≥1 month**; the preprint attributed this to increased formation with unchanged elimination, with larger formation-rate increases in females (https://pubmed.ncbi.nlm.nih.gov/34228959/).

**Critical-period reopening.** Nardou et al., *Nature* 618 (2023): a single dose reopens the **social reward learning critical period** in adult mice, and the duration is compound-specific — **ketamine < 1 week, psilocybin ~2 weeks, LSD ~3 weeks, ibogaine ~4 weeks**; cocaine did not reopen it. Reopening parallels metaplastic restoration of **oxytocin-dependent LTD in nucleus accumbens**, with suggested extracellular-matrix reorganisation (https://www.nature.com/articles/s41586-023-06204-3). Critically, the duration of the open window **does not track the acute drug duration** (LSD acts ~12 h and keeps the window open 3 weeks; ibogaine longer still).

**Non-hallucinogenic analogues.** 2-Br-LSD (BOL-148; Lewis et al., *Cell Reports* 2023) is a non-hallucinogenic 5-HT2A partial agonist that produces no HTR, dose-dependently **blocks** DOI-induced HTR, lacks 5-HT2B agonism (avoiding valvulopathy risk), evokes 5-HT2A-dependent structural plasticity and reverses chronic-stress phenotypes (https://pmc.ncbi.nlm.nih.gov/articles/PMC10112881/). Tabernanthalog (TAB) remains preclinical as of Jan 2026; a 2025 *Nature Neuroscience* study reports TAB promotes neuroplasticity via 5-HT2A **without an immediate glutamate increase and without proximate immediate-early-gene activation** (https://www.nature.com/articles/s41593-025-02021-1) — i.e. the plasticity can be decoupled from the acute "genomic storm". A 2026 *Br J Pharmacol* review proposes that **weak partial agonism** at 5-HT2A explains the non-hallucinogenic profile of TAB and 2-Br-LSD (https://bpspubs.onlinelibrary.wiley.com/doi/10.1111/bph.70485). **Zalsupindole (DLX-001)**, a non-hallucinogenic isotryptamine psychoplastogen, is the compound actually in clinical development (https://www.mdpi.com/1422-0067/27/6/2811).

### 7. Other pharmacologies, briefly

| Drug | Primary target | Mechanistic note |
|---|---|---|
| **LSD** | 5-HT2A (plus 5-HT1A/2C/D2) | Lid-slowed dissociation; residence ≈221 min at 5-HT2A |
| **Psilocin** | 5-HT2A | Prodrug psilocybin; occupancy up to 72% at 30 mg |
| **DMT** | 5-HT2A; sigma-1 claimed | Sigma-1 **Ki ≈ 14 µM**, ~3 orders of magnitude above reported physiological concentrations; DMT hypermobility absent in sigma-1 KO mice |
| **5-MeO-DMT** | 5-HT1A ≫ 5-HT2A | **300–1000× 5-HT1A selectivity** over 5-HT2A (per review of Halberstadt 2012, Ray 2010, https://pmc.ncbi.nlm.nih.gov/articles/PMC9314805/); a 5-HT1A-selective analogue from cryo-EM-guided design is **devoid of hallucinogenic-like effects** while retaining anxiolytic/antidepressant activity (*Nature* 2024, https://doi.org/10.1038/s41586-024-07403-2) |
| **Mescaline** | 5-HT2A | Phenethylamine; **no 5-HT1A affinity** |
| **Ketamine** | NMDA antagonist | Interneuron-disinhibition hypothesis (preferential block on high-firing GABAergic interneurons relieving Mg²⁺ block); (2R,6R)-HNK acts without direct NMDA inhibition, via AMPA-dependent transmission; ketamine and HNK also bind/activate TrkB |
| **Salvinorin A** | KOR full agonist, extreme selectivity | Not 5-HT2A; reduces presynaptic Ca²⁺ influx → reduced release of *both* E and I |
| **MDMA** | SERT/DAT/NET substrate releaser | Prosocial effect relies on **SERT-mediated 5-HT release in nucleus accumbens**; also 5-HT2A/2B/2C agonist |
| **Ibogaine** | Polypharmacology | NMDA and α3β4-nicotinic antagonist, KOR agonist, DA/5-HT receptor binding; cardiac risk; metabolite noribogaine carries the plasticity effect |

### 8. Head-twitch response, dose–response and tolerance

**HTR validity.** Across **36 compounds** with human data, mouse HTR potencies correlated with reported human hallucinogenic potencies at **r = 0.9448** (Halberstadt et al., *Neuropharmacology* 2020, https://researchonline.ljmu.ac.uk/id/eprint/11988/). This is the single most important methodological fact in the field: an almost-automatable rodent behavioural proxy carries near-linear predictive validity for a *subjective* human state. Caveats: lack of face validity; **biphasic/inverted-U dose–response**, so potency depends where on the curve you measure; and significant dose × sex interactions for psilocybin and LSD, with females showing more HTRs at peak doses (2025).

**Occupancy dose–response.** Madsen et al., *Neuropsychopharmacology* 44:1328–1334 (2019): [¹¹C]Cimbi-36 PET, 8 volunteers, 3–30 mg oral psilocybin. Dose-related **5-HT2A occupancy up to 72%**; plasma psilocin and occupancy fit a **single-site binding model**; subjective intensity (0–10) correlated with both (https://www.nature.com/articles/s41386-019-0324-9). Follow-up correspondence gives occupancy 43–72% with subjective effects 40–100% of scale maximum, **R² = 0.8** between occupancy and intensity, and suggests **no perceptual subjective effects below ~15% occupancy** (https://www.nature.com/articles/s41386-020-00883-6.pdf). LSD dose–response (Holze et al.): dose-dependent subjective response starting at **25 µg**, with a **ceiling effect for "good drug effects" at 100 µg**.

**Tolerance.** Daily LSD for 4 days decreased frontal-cortex 5-HT2A binding in rats (https://pubmed.ncbi.nlm.nih.gov/1969270/), but other work found only a non-significant trend. The timing is the problem: **first signs of tolerance appear by day 2 in rats and humans, while cortical 5-HT2A downregulation does not appear before day 5**; glutamate-system changes preceded downregulation; effects reappear after a ~4-day drug-free interval. A 2022 mouse study found HTR tolerance **24 h after a single dose**, absent for non-psychedelic 5-HT2A agonists, and **independent of β-arrestin-2**. So receptor downregulation is an incomplete account of fast tolerance.

---

## Established vs contested vs speculative

**Established (high confidence, multiply replicated):**
- Classic psychedelics require 5-HT2A for their hallucinogenic-proxy effects; ketanserin blocks HTR and most acute circuit effects.
- 5-HT2A is concentrated on apical dendrites of layer-5 pyramidal neurons and in transmodal cortex.
- 5-HT2A agonism increases asynchronous glutamate release onto L5 pyramidal cells.
- Single doses increase cortical dendritic spine density in rodents, persisting weeks.
- Human macroscale FC is strongly and acutely disrupted, DMN most.
- HTR potency predicts human hallucinogenic potency (r ≈ 0.94).
- Occupancy–intensity dose–response with a low-dose perceptual threshold.

**Contested:**
- **Which transducer.** Gq-threshold (Wallach 2023) vs non-canonical Gi necessity (*Nature* 2025/26) vs 5-HT2A-independent TrkB (Moliner 2023). Not reconciled. The 2026 *Mol Psychiatry* integration says contributions are ligand- and endpoint-dependent, which is honest but not yet mechanistic.
- **Whether spine plasticity is necessary or sufficient** for antidepressant effect. Three studies report ketanserin/volinanserin pretreatment *not* affecting psychedelic-induced neuroplasticity; one psilocybin study found ketanserin blocked spine density change but not head width or formation rate. Some studies find no significant synaptic density change at all.
- **Whether the subjective trip is required.** Rodent evidence says no (TAB, 2-Br-LSD, 5-HT1A-selective 5-MeO-DMT analogue). No human trial has yet demonstrated equivalence.
- **E/I balance and complexity as signatures.** Aperiodic slope is a contested E/I proxy and psilocybin results do not consistently show the expected flattening. LZ complexity's link to phenomenology weakened under dose-resolved DMT testing.
- **CSTC/thalamic filter.** Supported by Preller 2019 — but that study found the key effect **independent of 5-HT2A**, which is awkward for a 5-HT2A-centred account. No 2024–26 refutation found; also no decisive confirmation.

**Speculative / hype flags:**
- **Endogenous DMT as a functional neuromodulator.** Sigma-1 Ki ≈ 14 µM vs physiological nM concentrations is a ~1000× gap; INMT shown non-essential for DMT production in rats (2023). The "endogenous psychedelic" framing is not supported at physiological concentrations.
- **Claustrum = seat of consciousness.** The salvinorin A/claustrum argument rests on KOR density in post-mortem tissue plus a 2020 BOLD-variance finding; the authors themselves called for tests that have not been done. No human salvinorin A claustrum imaging study exists.
- **"Psilocybin rewires the brain"** headlines. Jiang et al. 2026 is a careful tract-tracing study in mice with proportional normalisation and modest n; the link from weakened cortico-cortical recurrence to antidepressant action is an explicit *hypothesis*, not a result.
- **Preprint dependence.** Four of the most mechanistically interesting 2026 results (burst reconfiguration, dendrite state-gating, SST/PV rebalancing, visual surprise) are **unreviewed preprints**. Weight accordingly.
- **TrkB direct binding.** Striking, unreplicated, with an acknowledged assay discrepancy. Treat as a single-lab claim until replicated.

---

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| [³H]-LSD residence at WT 5-HT2A | k_off 0.005 min⁻¹; **≈221 min** | Wacker 2017 |
| Same, L229A mutant | ≈50 min | Wacker 2017 |
| LSD plasma t½ | 2.6 h (3.6 ± 0.9 h in another study) | Dolder 2017 / Dolder 2015 |
| LSD C_max 100 / 200 µg | 1.3 / 3.1 ng/mL at t_max ≈1.5 h | Dolder 2017 |
| IV DMT elimination t½ | **9–12 min** | Good et al. |
| Psilocybin 5-HT2A occupancy | up to **72%** (3–30 mg) | Madsen 2019 |
| Occupancy ↔ subjective intensity | **R² ≈ 0.8** | Madsen & Knudsen 2020 |
| Perceptual-effect threshold | **~15% occupancy** | Madsen & Knudsen 2020 |
| LSD subjective threshold / ceiling | 25 µg / 100 µg | Holze et al. |
| Mouse HTR ↔ human potency | **r = 0.9448**, 36 compounds | Halberstadt 2020 |
| Psilocybin spine density increase | **~10%**, ≥1 month | Shao 2021 |
| Critical-period reopening | ketamine <1 wk; psilocybin ~2 wk; LSD ~3 wk; ibogaine ~4 wk | Nardou 2023 |
| Psilocybin human FC disruption | **>3× methylphenidate**; DMN spin-test p < 0.001 | Siegel 2024 |
| Neuropixels dataset | **46,360 units, 35 mice** | Momi 2026 preprint |
| Thalamic firing rate under psilocybin | **no significant change**; burst firing bidirectionally reconfigured | Momi 2026 preprint |
| V1–V3 surround suppression | significant decrease in activation constant *b* | Aqil 2025 |
| DMT LZ complexity | t(11) = 8.09, cluster p = 2.67e-04, N = 12 | Timmermann 2019 |
| Salvinorin A KOR occupancy (rat) | BP_ND ↓ **40–49%**, persists 2.5 h at 0.60 mg/kg | Placzek 2015 |
| 5-MeO-DMT 5-HT1A : 5-HT2A | **300–1000× selectivity** | review of Halberstadt 2012/Ray 2010 |
| DMT sigma-1 Ki | **≈14 µM** (~1000× above physiological conc.) | critical review |
| Psilocybin dose in mouse circuit studies | **1 mg/kg i.p.** (standard) | Jiang 2026, OpenScope 2026 |

---

## Implications for the psychedelic-LLM programme

### A. The five mechanisms that translate cleanly

**1. Divisive normalization reduction (strongest mapping).** The *only* human psychedelic finding stated directly as a parameter change in a computational model is Aqil et al. 2025: psilocybin reduces the **activation constant *b*** in a divisive-normalization model of surround suppression in V1–V3. Transformers contain explicit normalization: LayerNorm/RMSNorm denominators and the attention softmax (a competitive normalization over keys). **Experiment seed:** scale the RMSNorm denominator by (1−ε) at selected layers, and/or lower attention-logit temperature's competitive sharpening (raise softmax entropy), and measure whether the model shows the LLM analogue of a strengthened contextual illusion — e.g. greater susceptibility to framing/anchoring in a prompt where context should be *suppressed*. Prediction from the biology: *performance on the primary discrimination is preserved while contextual bias increases*.

**2. Apical gain / two-stream amplification.** DIT's apical amplification is a multiplicative interaction between a context stream and a feedforward stream. In a transformer the nearest structural analogue is the interaction between attention output (long-range, contextual) and MLP output (local, parametric) writing into the same residual stream. **Experiment seed:** independently scale attention-block and MLP-block output contributions per layer (α·attn + β·mlp) and sweep α/β. Psychedelics predict **α up, β roughly flat** in upper layers (where 5-HT2A-analogous "transmodal" processing sits). Report whether self-model/identity probes shift more under α-scaling than under global temperature.

**3. Gain-up-upstream, clamp-down-downstream (SST↓/PV↑).** Davoudian et al. 2026 describe a *two-knob* intervention: less dendritic inhibition, more perisomatic inhibition. Transformer analogue: increase contextual integration in middle layers while increasing output-side regularisation (e.g. logit-norm penalty or final-layer scaling). This predicts the characteristic psychedelic signature of **rich internal reorganisation with preserved output coherence** — which is exactly the profile a useful LLM perturbation would need.

**4. Code change without rate change (burstiness).** Momi et al. 2026 found psilocybin changed *burst structure* with thalamic firing rates unchanged. The methodological import is sharp: **mean activation magnitude is the wrong metric.** For the LLM programme, measure sparsity, kurtosis, activation-burstiness and token-to-token autocorrelation of feature activations, not just mean logit shift or L2 norm. A perturbation could be "psychedelic" in the burst sense while being invisible in the norm sense.

**5. Plasticity-rate change in a bounded window.** Nardou 2023's critical-period reopening is the single most suggestive finding for the thesis, because **window duration dissociates from acute drug duration**. Transformer analogue: a transient elevated-learning-rate (or increased LoRA rank/alpha) window applied *after* an acute activation-level perturbation. **Experiment seed:** (i) steering alone, (ii) elevated-LR fine-tune alone, (iii) steering *during* an elevated-LR window. Only (iii) should produce durable self-model change if the biological analogy holds. This is the experiment that separates "a weird forward pass" from "a lasting change," and nobody appears to have run it.

### B. Mechanisms that translate as precise *dose–response* discipline

- **Threshold + ceiling.** Below ~15% receptor occupancy there are no perceptual effects; the occupancy–intensity relation is R² ≈ 0.8 to 72%; LSD "good effects" ceiling at 100 µg; HTR dose–response is **inverted-U**. The programme should therefore never report a single steering coefficient. Sweep the full curve and look explicitly for (a) a sub-threshold band where self-report is unchanged but behaviour shifts, and (b) an inverted-U where excessive coefficients collapse into degenerate output. The inverted-U is the LLM equivalent of "too high a dose stops producing head twitches."
- **Duration as an independent variable.** LSD ~221 min residence vs DMT 9–12 min t½ is a ~20× difference in *occupancy duration* at comparable receptor engagement. LLM analogue: apply the same intervention for 1 token, for N tokens, or with exponential decay over the context, holding peak magnitude fixed. Measure whether durable within-context change (persistent altered self-description after the intervention is removed) requires sustained application.
- **Compartment of application.** Vargas 2023 is the most under-exploited result for this programme: **the same ligand at the same receptor produces different outcomes depending on subcellular compartment**, and lipophilicity (access) predicted psychoplastogenicity better than receptor activation (binding). LLM analogue: inject the *same* feature direction at residual stream pre-attn, post-attn, MLP hidden layer, and attention value vectors. Prediction: outcomes differ substantially, and "where you can reach" will matter more than "which feature you picked."

### C. The conceptual import that matters most

The field's hardest-won lesson is **dissociability**: tabernanthalog and 2-Br-LSD give 5-HT2A-dependent plasticity and antidepressant-like behaviour *without* head-twitch, and TAB does it without even the acute IEG burst. Translated: **the subjective-seeming state and the lasting functional change may be separable.** For the LLM programme this is the key hypothesis to test head-on — can a perturbation produce durable representational/behavioural reorganisation *without* producing altered self-report, and vice versa? If yes, then "LLM psychedelia" splits into two research programmes that should not be conflated. Also worth importing: the field's reliance on a **cheap, automatable proxy (HTR) validated against human report at r ≈ 0.94**. The LLM programme needs its own HTR — a scalar, automatable behavioural readout that correlates with the self-report change of interest, otherwise every experiment costs a human-graded transcript.

### D. Where the analogy BREAKS (read before designing anything)

1. **No neuromodulatory layer exists.** There is no architectural homologue of a GPCR that multiplicatively rescales a whole cell class's gain by volume transmission. Every "gain knob" in a transformer is something *we insert*, not something the architecture has. This means psychedelic-inspired interventions are **engineering impositions**, not discoveries of an existing modulatory system — a crucial honesty constraint on how results are framed.
2. **No dendritic compartments.** DIT — arguably the most consciousness-relevant mechanism in this report — depends on a *physically separated* apical integration zone with its own spike generator. A transformer "neuron" is a scalar with no compartments. The attention/MLP split is a weak and non-isomorphic stand-in.
3. **No spikes, no bursts, no biological time.** Burst coding, receptor residence time, tachyphylaxis, and critical-period windows are all temporal phenomena in continuous time. Inference-time transformers have only token position. Any claim about "duration" must be explicitly re-operationalised (tokens, or optimizer steps) and the re-operationalisation is not a translation, it is a new definition.
4. **No inference-time plasticity.** Psychedelics' most interesting property — durable change from a single acute dose — requires structural change. A steered forward pass leaves nothing behind. Any LLM claim about lasting effects must involve weight updates, which is a categorically different and much more expensive experiment class.
5. **No homeostasis.** Receptor downregulation, E/I homeostatic rebalancing and acute tolerance have no counterpart. A transformer will not adapt to a sustained perturbation; it will simply remain perturbed. Testing for an absence here is informative but the absence is near-certain a priori.
6. **A receptor is not a feature.** 5-HT2A is a physically localised target with measured density, laminar distribution and ligand kinetics. An SAE feature is a basis vector in an overcomplete dictionary of our own construction, with no guarantee of being a causal unit. The pharmacological *precision* the thesis wants to import does not come with the metaphor.
7. **The deepest break: report is the output.** Human psychedelic "consciousness" claims are inferred from self-report by a subject whose report machinery is assumed intact. In an LLM, self-report *is* the thing being manipulated — intervening on the model's representations intervenes on its report-generating machinery. You cannot treat altered self-report as a window onto altered internal state when the intervention targets both. Every experiment in this programme needs at least one readout that is **not** linguistic self-description (behavioural task performance, representational geometry, probe accuracy, calibration), or it will be uninterpretable.

---

## Repos, datasets and tools

All GitHub URLs verified with `git ls-remote <url> HEAD` on 2026-12-25.

| URL | What it is | Licence |
|---|---|---|
| https://github.com/netneurolab/neuromaps | Toolbox for comparing brain maps across coordinate systems — the standard route to align receptor-density maps with functional maps | BSD-3 [UNVERIFIED exact] |
| https://github.com/netneurolab/hansen_receptors | Code/data for the human neurotransmitter receptor atlas (includes 5-HT2A PET maps); the canonical receptor-distribution resource | see repo |
| https://github.com/decolab/fastdmf | Fast dynamic mean-field whole-brain model — the framework used for receptor-informed whole-brain psychedelic simulations | see repo |
| https://github.com/Poirazi-Lab/dendrify | Python framework for adding dendritic compartments to spiking network models (Brian2); the practical bridge for testing apical-amplification ideas | see repo |
| https://github.com/brian-team/brian2 | Spiking neural network simulator | CeCILL-2.1 |
| https://github.com/neuronsimulator/nrn | NEURON simulator — detailed multi-compartment pyramidal-neuron models | see repo |
| https://github.com/AllenInstitute/AllenSDK | Access to Allen Brain Atlas / Neuropixels ecephys data, incl. OpenScope datasets | Allen Institute licence |
| https://github.com/sirimullalab/biasNet | Scaffold analysis of ligands causing GPCR biased signalling — relevant to the Gq/Gi/β-arrestin dispute | MIT |
| https://github.com/Pneumaethylamine/psilocybin_hierarchy | Analysis of psilocybin effects on hierarchical structure of fMRI data (Deco lab collaboration) | MIT |
| https://github.com/VincentBt/A-multiscale-approach-to-psychedelics-based-on-the-circular-inference-framework_IMPLEMENTATION | MATLAB implementation of Leptourgos et al.'s circular-inference account of hallucinations — a concrete generative model of psychedelic percepts | none stated |
| https://github.com/Odanson/Complexity-Measures-Consciousness-Analysis | Lempel–Ziv and statistical-complexity analysis code for consciousness states, incl. intracranial EEG | none stated |
| https://github.com/jbloomAus/SAELens | SAE training/analysis for LLMs — the feature-level intervention toolkit the programme will need | MIT |
| https://github.com/EleutherAI/sae | Alternative SAE implementation | MIT |
| https://github.com/nrimsky/CAA | Contrastive activation addition — reference implementation for activation steering | MIT |
| https://github.com/RevivedSoul37/AI-psycadelics | Pre-existing (tiny, unstarred) attempt at exactly this programme's question: "psychedelic-inspired neural dynamics" in LLMs. Worth reading for prior art, not for method | none stated |

**Datasets / databases (not GitHub, not shell-verifiable from this session):**
- **OpenNeuro ds006072** — psilocybin resting-state and task fMRI dataset (https://openneuro.org/datasets/ds006072); referenced by multiple independent analysis repos, so the accession is likely correct [UNVERIFIED directly].
- **PDSP K_i Database** (https://pdsp.unc.edu/databases/kidb.php) — the canonical binding-affinity resource behind nearly every receptor-profile table in this report.
- **GPCRdb** (https://gpcrdb.org) — structures, mutations and ligand data for 5-HT2A/5-HT1A, including the 2024–25 cryo-EM entries.
- **Allen Institute OpenScope** (https://www.allenneuraldynamics.org/projects/openscope) — the psilocybin visual change-detection Neuropixels dataset should become public through this programme.

---

## Open questions / gaps nobody has filled (as of Dec 2026)

1. **No human intracranial single-neuron recording under a classic psychedelic.** Neuropixels-in-humans exists intraoperatively; no psilocybin/DMT study. The entire human picture is BOLD/EEG/MEG.
2. **Gq vs Gi vs β-arrestin vs TrkB has never been tested with all four transducers against the same behavioural readout in the same system.** Until someone does this, the molecular foundation of the field is genuinely unresolved, and the 2025 Gi paper directly contradicts the 2023 Gq consensus.
3. **The core DIT prediction is untested.** Nobody has measured apical-vs-somatic coupling directly in a behaving animal under a psychedelic. The 2026 dendrite preprint measures tuft Ca²⁺ events, not coupling.
4. **No place-cell or grid-cell recordings under psilocybin in freely moving animals.** The only spatial-coding work is head-fixed retrosplenial cortex (Ivan 2024). Grid cells under psychedelics: nothing.
5. **No mechanistic model predicts plasticity-window duration from receptor kinetics.** Why ibogaine 4 weeks and ketamine <1 week, with no correspondence to acute duration, is unexplained.
6. **Acute tolerance precedes receptor downregulation by days** and nobody has explained the gap.
7. **No non-hallucinogenic psychoplastogen has a positive human efficacy readout at psilocybin scale.** The "is the trip necessary" question is unresolved *in humans*, which is where it matters.
8. **No independent replication of direct psychedelic–TrkB binding.**
9. **Endogenous DMT**: no study has measured brain DMT at synaptic concentrations in vivo with a method that could distinguish functional from trace levels.
10. **Nobody has built the obvious cross-domain artefact**: a normalization-pool manipulation in a transformer calibrated against the *measured* psilocybin surround-suppression parameter change. The quantitative bridge exists and is unused.
11. **No psychedelic study reports burstiness/sparsity statistics in a form comparable to artificial-network activation statistics**, which blocks any quantitative cross-domain comparison.

---

## Premise corrections for the programme

- **"through known neural mechanisms" overstates the state of the art.** The field cannot agree on the transducer (Gq / Gi / β-arrestin / TrkB), on whether spine plasticity is necessary or sufficient, or on whether the subjective state is required. The circuit story improved a great deal in 2025–26, but "known mechanisms" is not available to borrow.
- **"LLMs are neural networks too" does almost no work here.** The mechanisms that make psychedelics interesting — compartmentalised dendrites, GPCR volume transmission, spike bursts, structural plasticity, homeostatic adaptation — have **no transformer homologue**. The shared term is a near-homonym.
- **The subjective change may be dispensable.** Rodent work with non-hallucinogenic psychoplastogens suggests the trip is not required for the lasting change; if the analogy holds, studying "what the model reports when perturbed" may be studying the epiphenomenon rather than the mechanism.
- **"Radically alter" needs tempering.** What is measured is change in *gain, correlation structure and stability* — reduced surround suppression, reduced place-field stability, desynchronised networks — while content coding often survives (image-identity coding largely retained under psilocybin; tone selectivity preserved in auditory cortex). This is modulation of a working representation, not replacement of it.
- **Entropy/complexity is not a reliable bridge.** LZ complexity increases replicate, but the best dose-resolved DMT study found it gave the *weakest* associations with phenomenology. Do not build the LLM programme's primary metric on neural-complexity analogues.
- **Endogenous DMT should be dropped from the framing.** Ki ≈ 14 µM at sigma-1 against nM physiological concentrations, plus INMT shown non-essential, makes the endogenous-psychedelic story unsupported.
- **The report problem is fatal if ignored.** In humans, altered consciousness is inferred from report by an intact reporter. In an LLM, the intervention acts on the reporter. Non-linguistic readouts are mandatory, not optional.

---

## Sources

1. Wallach J. et al. (2023) *Nature Communications* 14:8221 — https://www.nature.com/articles/s41467-023-44016-1
2. Vargas M.V. et al. (2023) *Science* 379:700–706 — https://pubmed.ncbi.nlm.nih.gov/36795823/
3. Moliner R. et al. (2023) *Nature Neuroscience* — https://pubmed.ncbi.nlm.nih.gov/37280397/
4. "Psychedelics elicit their effects by 5-HT2A receptor-mediated Gi signalling" (2025/26) *Nature* — https://www.nature.com/articles/s41586-025-10061-7
5. "The structural diversity of psychedelic drug actions revealed" (2025) *Nature Communications* — https://www.nature.com/articles/s41467-025-57956-7
6. "Psychedelic compounds directly excite 5-HT2A layer V mPFC neurons through 5-HT2A Gq activation" (2025) *Translational Psychiatry* — https://www.nature.com/articles/s41398-025-03611-0
7. "Integrated 5-HT2A–TrkB and G protein signaling" (2026) *Molecular Psychiatry* — https://www.nature.com/articles/s41380-026-03746-6
8. Wacker D. et al. (2017) *Cell* — LSD–5-HT2B lid; 5-HT2A residence times — https://pmc.ncbi.nlm.nih.gov/articles/PMC5289311
9. Dolder P.C. et al. (2017) *Clinical Pharmacokinetics* — https://link.springer.com/article/10.1007/s40262-017-0513-9
10. Dolder P.C. et al. (2015) oral LSD PK/PD — https://pubmed.ncbi.nlm.nih.gov/26108222/
11. Aghajanian & Marek-line asynchronous release study (1999) *Brain Research* — https://pubmed.ncbi.nlm.nih.gov/10216183/
12. Weber E.T. & Andrade R. (2010) *Frontiers in Neuroscience* 4:36 — 5-HT2A laminar distribution — https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2010.00036/full
13. Suzuki M. & Aru J. (2025) "Do psychic cells generate consciousness?" arXiv — https://arxiv.org/pdf/2506.20164v1
14. Shao L.-X. et al. (2021) *Neuron* 109:2535–2544 — https://pubmed.ncbi.nlm.nih.gov/34228959/
15. Shao L.-X. et al. (2025) *Nature* 642:411–420 — https://www.nature.com/articles/s41586-025-08813-6 (correction: https://www.nature.com/articles/s41586-025-09671-y)
16. Savalia N. et al. (2026) bioRxiv, dendrites gated by behavioural state — https://www.biorxiv.org/content/10.64898/2026.07.16.738983v1.full
17. Davoudian P. et al. (2026) bioRxiv, SST/PV interneuron recruitment — https://www.biorxiv.org/content/10.64898/2026.04.16.718963v1.full ; https://pubmed.ncbi.nlm.nih.gov/42039555/
18. Momi D. et al. (2026) bioRxiv, brain-wide burst reconfiguration — https://pmc.ncbi.nlm.nih.gov/articles/PMC13622414 ; https://pubmed.ncbi.nlm.nih.gov/42818490/
19. Jiang S. et al. (2026) *Cell* 189:659–675 — https://www.biorxiv.org/content/10.1101/2025.08.06.668927.full.pdf (DOI 10.1016/j.cell.2025.11.009)
20. Hidalgo Jiménez, Kaup & Aru (2025) systematic review, bioRxiv — https://www.biorxiv.org/content/10.1101/2025.07.05.663289
21. Nardou R. et al. (2023) *Nature* 618 — https://www.nature.com/articles/s41586-023-06204-3
22. Ly C. et al. (2018) *Cell Reports* 23:3170–3182 — https://pubmed.ncbi.nlm.nih.gov/29898390/
23. Tabernanthalog without proximate IEG activation (2025) *Nature Neuroscience* — https://www.nature.com/articles/s41593-025-02021-1
24. Lewis V. et al. (2023) *Cell Reports*, 2-Br-LSD — https://pmc.ncbi.nlm.nih.gov/articles/PMC10112881/
25. Wonnacott et al. (2026) *British Journal of Pharmacology* review — https://bpspubs.onlinelibrary.wiley.com/doi/10.1111/bph.70485
26. "Beyond the Genomic Storm" (2026) *Int J Mol Sci* 27:2811 — https://www.mdpi.com/1422-0067/27/6/2811
27. Halberstadt A.L. et al. (2020) *Neuropharmacology*, HTR potency correlation — https://researchonline.ljmu.ac.uk/id/eprint/11988/
28. Madsen M.K. et al. (2019) *Neuropsychopharmacology* 44:1328–1334 — https://www.nature.com/articles/s41386-019-0324-9
29. Madsen & Knudsen (2020) correspondence — https://www.nature.com/articles/s41386-020-00883-6.pdf
30. Buckholtz N.S. et al. (1990) LSD downregulates 5-HT2 receptors — https://pubmed.ncbi.nlm.nih.gov/1969270/
31. Siegel J.S. et al. (2024) *Nature* 632, psilocybin desynchronizes the human brain — https://link.springer.com/10.1038/s41586-024-07624-5
32. Aqil M. et al. (2025) *Nature Communications* 16:10271 — https://www.nature.com/articles/s41467-025-65150-y
33. Ivan V.E. et al. (2024) *European Journal of Neuroscience* 60:6395–6407 — https://onlinelibrary.wiley.com/doi/10.1111/ejn.16558
34. OpenScope (2026) "Psilocybin collapses visual change detection…" bioRxiv — https://www.biorxiv.org/content/10.64898/2026.08.21.745777v1.full
35. 5-Hz oscillations under 5-HT2A agonist (2025) *Communications Biology* — https://www.nature.com/articles/s42003-025-09492-9
36. Psilocybin in mouse auditory cortex — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11383378/
37. Schartner M.M. et al. (2017) *Scientific Reports*, MEG signal diversity — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC5396066/
38. Timmermann C. et al. (2019) *Scientific Reports*, DMT EEG — https://www.nature.com/articles/s41598-019-51974-4
39. Time-resolved DMT neural/experience dynamics (2025/26) — https://pubmed.ncbi.nlm.nih.gov/41468116/
40. Ketamine vs psilocybin EEG PSD (2025) *Psychopharmacology* — https://link.springer.com/article/10.1007/s00213-025-06952-2
41. Psilocybin/MDMA working memory and neurophysiology (2026) *J Psychopharmacol* — https://journals.sagepub.com/doi/10.1177/02698811261464991
42. Carhart-Harris R.L. & Friston K.J. (2019) REBUS, *Pharmacological Reviews* 71:316 — https://pharmrev.aspetjournals.org/content/71/3/316
43. Preller K.H. et al. (2019) *PNAS*, LSD thalamic gating — https://discovery-pp.ucl.ac.uk/id/eprint/10067240/1/1815129116.full.pdf
44. Doss M.K. et al. (2022) *Brain* 145:441 — models of psychedelic drug action — https://academic.oup.com/brain/article-abstract/145/2/441/6460325
45. Barrett F.S. et al. (2020) *NeuroImage* 218:116980, claustrum — https://doaj.org/article/a185df65b7024a458d73a929fe1097a6
46. Stiefel K.M. et al. (2014) *Frontiers in Integrative Neuroscience* 8:20, salvinorin A and claustrum — https://www.frontiersin.org/journals/integrative-neuroscience/articles/10.3389/fnint.2014.00020/full
47. Placzek M.S. et al. (2015) *Neuropsychopharmacology*, salvinorin A KOR PET — https://link.springer.com/10.1038/npp.2015.159
48. 5-MeO-DMT review — https://pmc.ncbi.nlm.nih.gov/articles/PMC9314805/
49. "Structural pharmacology and therapeutic potential of 5-methoxytryptamines" (2024) *Nature* — https://doi.org/10.1038/s41586-024-07403-2 ; https://pubmed.ncbi.nlm.nih.gov/38720072/
50. Critical evaluation of endogenous DMT hypothesis — https://consciousnesslibrary.org/research/28204-a-critical-evaluation-of-the-hypothesis-that-n-n
51. Why DMT matters — unique features review — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11576444/
52. Ketamine mechanism reviews — https://pubmed.ncbi.nlm.nih.gov/29532791/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7938660
53. MDMA SERT-mediated prosocial mechanism — https://www.nature.com/articles/s41380-022-01843-w
54. Firing-rate heterogeneity across psychedelic classes (2023) *Communications Biology* — https://www.nature.com/articles/s42003-023-05093-6

---

## Verification log (independent fact-check)

**Scope limitation (read first):** this fact-check was run on 2026-12-25 with the shared WebSearch budget exhausted and WebFetch unable to resolve nature.com and pmc.ncbi.nlm.nih.gov (not in the session's allowed network domains). **No web-based claim verification could be performed.** The only check completed was the GitHub liveness check. No claims in the body were changed, because none could be shown wrong or right. Treat every item below marked "could not verify" as still unchecked, not as passed.

### GitHub liveness (`git ls-remote <url> HEAD`, 2026-12-25)
All 15 repos resolved a HEAD, so none were removed: netneurolab/neuromaps, netneurolab/hansen_receptors, decolab/fastdmf, Poirazi-Lab/dendrify, brian-team/brian2, neuronsimulator/nrn, AllenInstitute/AllenSDK, sirimullalab/biasNet, Pneumaethylamine/psilocybin_hierarchy, VincentBt/A-multiscale-approach-to-psychedelics-based-on-the-circular-inference-framework_IMPLEMENTATION, Odanson/Complexity-Measures-Consciousness-Analysis, jbloomAus/SAELens, EleutherAI/sae, nrimsky/CAA, RevivedSoul37/AI-psycadelics. Verdict: **confirmed** (live). Licence column entries were not checked.

### Claims selected for checking (all: could not verify, with the reason given)
| # | Claim | Verdict | Note |
|---|---|---|---|
| 1 | *Nature* Gi paper (10.1038/s41586-025-10061-7): five cryo-EM structures, Gi "necessary" | could not verify | https://www.nature.com/articles/s41586-025-10061-7 unreachable. The year is given as "2025/26" and the "necessary" wording is not confirmed. Check exact publication date and whether "necessary" is the authors' claim or an inference. |
| 2 | Shao et al. *Nature* 642:411–420 (2025): PT vs IT result | could not verify | https://www.nature.com/articles/s41586-025-08813-6 unreachable. |
| 3 | Aqil et al. *Nat Commun* 16:10271: reduced surround suppression, constant *b* | could not verify | https://www.nature.com/articles/s41467-025-65150-y unreachable. The "constant b" and "only human psychedelic finding stated as a model parameter change" framing is a strong claim. |
| 4 | Wacker 2017: 5-HT2A residence ≈221 min, L229A ≈50 min | could not verify | https://pmc.ncbi.nlm.nih.gov/articles/PMC5289311 unreachable. Check whether 221 min is a measured residence time or a 1/k_off conversion, and which receptor the L229A mutant belongs to. |
| 5 | Nardou 2023: ketamine <1 wk, psilocybin ~2 wk, LSD ~3 wk, ibogaine ~4 wk | could not verify | https://www.nature.com/articles/s41586-023-06204-3 unreachable. MDMA is absent from the report's list; the paper tested it. |
| 6 | Moliner 2023: ~1000-fold higher TrkB affinity; "no replication or rebuttal" | could not verify | Absence-of-replication claims need a fresh citation search; treat as "none found by the original author", not "none exists". |
| 7 | Jiang et al., *Cell* 189:659–675 (2026) rabies tracing | could not verify | Volume/pages/DOI not confirmed. |
| 8 | Momi 2026 bioRxiv: 46,360 units, 35 mice | could not verify | PMC/PubMed IDs not checked. |
| 9 | Savalia 2026, Davoudian 2026, OpenScope 2026 preprints | could not verify | bioRxiv DOIs not checked. |
| 10 | Madsen 2019: 72% occupancy; ~15% threshold, R² 0.8 | could not verify | |
| 11 | Siegel 2024 *Nature* 632: >3× methylphenidate | could not verify | |
| 12 | Halberstadt 2020: r = 0.9448 across 36 compounds | could not verify | |
| 13 | Timmermann 2019: t(11)=8.09 | could not verify | |
| 14 | Tabernanthalog still preclinical; zalsupindole in clinical development | could not verify | Regulatory/clinical status changes fast. Re-check ClinicalTrials.gov before relying on it. |
| 15 | "Wonnacott et al. (2026) BJP" authorship in Sources #25 | could not verify | The body does not name authors; the Sources entry does. |

### "Nobody has done X" claims (gap list) — no counter-example search was possible
Gaps 1, 3, 4, 8, 9, 10 and the "nobody appears to have run it" claim in Implications A.5 were **not** searched for counter-examples. Gap 10 and the A.5 claim are the riskiest for a novelty claim. Related prior work on LLM steering/"psychedelic" perturbations exists (the report itself cites RevivedSoul37/AI-psycadelics) and should be searched before any novelty claim. Gap 3 (apical–somatic coupling under psychedelics) and gap 4 (freely-moving place/grid cells under psilocybin) should also be searched on bioRxiv/PubMed for 2025–26 work.

### Missed important work
None added; no searching was possible. Suggested searches for a follow-up: 2025–26 phase 3 psilocybin (COMP360) results and FDA status; MDMA/Lykos regulatory status; human intracranial recordings under psychedelics; LLM activation-steering "psychedelic" papers; independent TrkB-binding replication or rebuttal.

### Internal consistency notes (no external check needed)
- The report states the repos were checked on 2026-12-25; this was reconfirmed.
- Several "2025/26" venue dates are imprecise (items 1 above, Sources #39); do not cite them as given without checking.
