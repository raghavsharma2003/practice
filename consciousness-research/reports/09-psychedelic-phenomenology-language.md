# Phenomenology of psychedelic states, language effects, and text datasets

*Domain report 09. Compiled 2026-12-25.*

**How to read the evidence tags.** This session could not open arxiv.org or pmc.ncbi.nlm.nih.gov (they would need to be allowed in the session's network settings), so WebFetch use stopped there. **Every literature claim below rests on web-search result titles, abstracts and summaries, not on a full-text reading.** Treat numbers as "located, not audited". Before any number goes into a paper, check it against the PDF. GitHub repositories were checked directly. **An independent fact-check on 2026-12-25 could re-verify very few of the literature claims** (search budget and network limits); see the Verification log at the end for what was and was not checked. **[UNVERIFIED]** marks claims from background knowledge, secondary blogs, or anything the search did not confirm.

## TL;DR

- The best-quantified human signature of acute psychedelic language is modest and specific: under LSD, **more talk, a smaller lexicon, simpler and less connected structure, and more similar neighbouring words** (Sanz 2021; Wießner 2023). This is a ready-made, falsifiable target pattern for a perturbed LLM. Plain temperature increases should push lexical diversity the *opposite* way (a prediction to test).
- The famous "wider spreading activation" result rests on very small studies (n=8 psilocybin, n=10 LSD), with only a trend on follow-up. An LLM can test the same construct with thousands of items.
- Questionnaires (5D/11D-ASC, MEQ30, EDI, CEQ, EBI) measure retrospective self-report. They are not suitable as a primary readout for an LLM, which has read the items and the trip reports.
- LLMs already produce "convincing" trip narratives from a prompt (model-self-rated MEQ-30, scaled 0–1, 0.046 → 0.748 in one preprint). Such text is evidence of imitation and nothing more.
- Dose matters in humans: perceptual and positive ego-dissolution ratings scale with psilocybin dose, challenging-experience ratings barely do; 200 µg LSD adds anxiety relative to 100 µg.
- "Psychedelic" is not one perturbation. 5-HT2A agonists, 5-MeO-DMT, ketamine (NMDA) and salvinorin A (κ-opioid) give overlapping but separable text signatures.
- Durable changes (openness, metaphysical beliefs, consciousness attribution) are real findings but mostly from self-selected, expectancy-laden, unblinded samples.
- FIBUS (McGovern 2024) predicts psychedelics raise the *felt truth* of ideas, including false ones. This has a clean LLM analogue (rated truth and profundity of false statements under perturbation).
- Erowid's terms **prohibit AI/LLM training and analysis without written permission**. Do not use scraped dumps.
- Several small projects have already "dosed" LLMs (prompting, sampler settings, activation noise, attention manipulation). In the searches run here, **none** was seen to use a pre-registered human-signature match with active-placebo perturbations and interpretable features. This is an absence in a limited search, not an established novelty claim; run a dedicated prior-art search before claiming it.

## Findings

### 1. Measurement instruments

| Instrument | What it measures | Key facts | Source |
|---|---|---|---|
| 5D-ASC / OAV | Oceanic Boundlessness (OB), Dread of Ego Dissolution (DED), Visionary Restructuralization (VR), plus auditory and vigilance dimensions | Retrospective visual analogue ratings. The OB/DED/VR core is the usual dose-response target | [Hirschfeld & Schmidt 2021, J Psychopharmacol](https://journals.sagepub.com/doi/10.1177/0269881121992676) |
| 11D-ASC | Lower-order subscales of the core: unity, spiritual experience, blissful state, insightfulness, disembodiment, impaired control and cognition, anxiety, complex imagery, elementary imagery, audio-visual synaesthesia, changed meaning of percepts [UNVERIFIED list, background: Studerus 2010] | Derived from pooled experimental data | [PubMed 20824211](https://pubmed.ncbi.nlm.nih.gov/20824211/) |
| MEQ30 | Mystical; positive mood; transcendence of time/space; ineffability | CFA supported in 184 participants from five lab psilocybin studies (≥20 mg/70 kg) | [Barrett et al. 2015](https://pubmed.ncbi.nlm.nih.gov/26442957/) |
| EDI | Ego dissolution, 8 items | Online validation; separated psychedelic from cocaine/alcohol experiences with >85% accuracy (using ego-dissolution and ego-inflation ratings) | [Nour et al. 2016, Front Hum Neurosci](https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2016.00269/pdf) |
| CEQ | Challenging experience, 26 items, 7 subscales (fear, grief, physical distress, insanity, isolation, death, paranoia [subscale names UNVERIFIED]) | German validation supported 7 factors. The same study did **not** support the EDI's single factor (only 5 of 8 items loaded together) | [German CEQ/EDI validation](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8926265/) |
| EBI | Emotional breakthrough, 6 items | Validated on 279 online participants | Roseman et al. 2019; seen via [open-foundation summary](https://open-foundation.org/?p=24551) |
| Microphenomenology | Trained interview reconstructing the fine temporal and experiential structure | Used with DMT and 5-MeO-DMT | [Neurosci Conscious 2025](https://academic.oup.com/nc/article/2025/1/niaf007/8116737) |
| Temporal Experience Tracing | Participant draws intensity of each dimension over time | DMT 20/40 mg, n=19 | [J Cogn Neurosci, Dec 2025](https://pubmed.ncbi.nlm.nih.gov/41468116/) |

Psychometric cautions: MEQ and neighbouring scales are so intercorrelated that they may index one thing ([2023 critique, Front Psychiatry](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2023.1077311/full)). Short forms MEQ-4 and CEQ-7 exist ([2024](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11658653/)). An unreviewed audit of MEQ-30 against trip-report text exists on GitHub (`chaiboo/erowid-vs-meq`; a single HTML page, no README, stating 11,963 Erowid reports, 9,553 of them on hallucinogens). It is built on scraped Erowid text, so do not reuse its data.

The **Altered States Database** pools published questionnaire scores (APZ, 5D-ASC, 11-ASC, PCI, HRS, MEQ30) across pharmacological and non-drug inductions; the 2022 revision covers 165 articles with data on [OSF 8mbru](https://osf.io/8mbru) ([Prugger et al. 2022, Sci Data](https://link.springer.com/10.1038/s41597-022-01822-4)). This is the ready source of **human dose-response vectors** to compare a model against.

### 2. Dose and time course

- A linear meta-regression of oral psilocybin found dose raises most 5D-ASC, MEQ30 and HRS scales, mainly perceptual alterations and positive ego dissolution. Challenging-experience effects were small and barely dose-modulated ([Hirschfeld & Schmidt 2021](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8058832/)). Linearity was chosen because tested doses do not span a sigmoid.
- LSD: pleasant "oceanic" dissolution rose over 25, 50, 100 µg and plateaued at 200 µg, where anxious ego dissolution rose sharply (review by Vollenweider & Smallridge, [Pharmacopsychiatry 2022](https://thieme-connect.com/products/ejournals/html/10.1055/a-1721-2914)).
- Head-to-head crossover (n=28; LSD 100/200 µg, psilocybin 15/30 mg): differences looked dose-dependent more than substance-dependent; LSD lasted longer; suggested equivalence 20 mg psilocybin ≈ 100 µg LSD ([Holze et al. 2022, Neuropsychopharmacology](https://pubmed.ncbi.nlm.nih.gov/35217796/)).
- **Stages.** The usual description (onset, somatic and elementary visuals; come-up; peak with complex imagery and self-alteration; plateau; return; "afterglow") is clinical lore more than a validated staging model [UNVERIFIED]. The best evidence for staged structure is for short-acting compounds: the 5-MeO-DMT microphenomenology study reports progression through phases, with contentless awareness only in the most extreme cases ([Neurosci Conscious 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12010161/)).
- Afterglow: ~24 h after 50 µg LSD (n=24), phonological fluency and visuospatial memory improved while cognitive flexibility was impaired ([Wießner et al. 2022](https://www.psypost.org/lsd-induces-both-an-afterglow-for-memory-performance-and-a-cognitive-hangover-study-finds/)).

### 3. Perceptual phenomena

**Visual geometry.** Klüver's form constants (tunnels/funnels, spirals, lattices, cobwebs) arise in neural-field models of V1 when the resting state loses stability; patterns map to the visual field through the retino-cortical transform (Bressloff, Cowan, Golubitsky, Thomas & Wiener, [Neural Comput 2002](https://dl.acm.org/doi/abs/10.1162/089976602317250861); Phil Trans B 2001). This depends on cortical topography, lateral connectivity and recurrent dynamics. A feedforward-per-token text model has no analogue. Generative-vision analogues exist: DeepDream "Hallucination Machine" ([Suzuki et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5700081)), whose videos also raised EEG entropy in a 2021 follow-up ([PubMed 34208923](https://www.pubmed.gov/34208923/)), and a hobby diffusion-model study ([repo](https://github.com/stafawashere/psychedelic-vision-study)) that **missed** its pre-set repetition, detail-retention, symmetry and sustained-motion criteria but **passed** its return-to-first-render criterion in the main (steady-input) run at all three seeds.

**Synaesthesia.** LSD increases spontaneous synaesthesia-like reports, but they fail consistency and inducer-specificity tests, so they are not genuine synaesthesia ([Terhune et al. 2016, Neuropsychologia](https://eprints-gro.gold.ac.uk/17844/1/Terhune%20et%20al.%202016%20Neuropsychologia.pdf)). Tryptamines show the highest incidence in survey data ([Luke et al. 2022](https://eprints-gro.gold.ac.uk/31151/8/Human%20Psychopharmacology%20-%202022%20-%20Luke%20-%20The%20chemical%20induction%20of%20synaesthesia.pdf)).

**Time.** Psilocybin increased the loss rate of internal duration representations in a reproduction task (1.5–5 s; n=12) ([Wackermann et al. 2008, Neurosci Lett](https://publications.igpp.de/index.cgi/bibliography/2UGJV2KM)). LSD microdoses (5–20 µg) instead caused *over*-reproduction of intervals ≥2 s without altered consciousness ([Yanakieva et al. 2019](https://link.springer.com/article/10.1007/s00213-018-5119-x)). "Time dilation" is therefore task- and dose-specific, not one effect. A 2025 preprint codes altered temporality in trip reports with a human-validated LLM (located, not read).

### 4. Unity, ineffability, contentless states

- **Contentless awareness.** 5-MeO-DMT is the main pharmacological candidate. In ceremonial-setting work, only the most extreme cases reported no self and no content with awareness retained; alpha and posterior beta power fell ([Neurosci Conscious 2025](https://academic.oup.com/nc/article/2025/1/niaf007/8116737)). With intranasal dosing in psychedelic-naive adults, most kept some sense of self even at high doses; few reported complete dissolution ([Sci Rep 2025](https://www.nature.com/articles/s41598-025-22620-z)).
- Under 12 mg inhaled 5-MeO-DMT (n=29, **no placebo**), EEG showed large but fragmented slow waves and lower-dimensional dynamics while participants remained experientially aware ([Blackburne et al. 2025, Cell Reports 44:116040](https://discovery.ucl.ac.uk/id/eprint/10215964/1/Blackburne%2C%20McAlpine%20et%20al%20%282025%29%20Complex%20slow%20waves%20in%20the%20human%20brain%20under%205MeO%20DMT.pdf)). This cuts against "psychedelics = higher entropy" as a universal rule.
- A nondual-meditation vs 5-MeO-DMT comparison proposes two routes to contentless awareness, one high-entropy and one low-entropy (Timmermann-led, 2025 preprint; authorship and details [UNVERIFIED]).
- **Ineffability** is measured by MEQ30 items and rises with dose (200 µg LSD > 30 mg psilocybin; Holze 2022). A 2025 preprint said to cover ~11,000 Reddit reports found ineffability language to be the main acute increase, with social language falling and cognitive language rising ([bioRxiv 2025.04.16.649217](https://sciety.org/articles/activity/10.1101/2025.04.16.649217); the search could not tie the Reddit result to this DOI with certainty, so [UNVERIFIED]). The 5-MeO-DMT retreat part is now published: more cognitive words, fewer social words, more voice jitter/shimmer; observational, not placebo-controlled ([Kuc et al. 2026, J Psychopharmacol, *Speech markers of psychological change following a psychedelic 5-MeO-DMT retreat*](https://journals.sagepub.com/doi/10.1177/02698811261443690)). The published summary seen does not mention the Reddit analysis, so do not cite the Reddit result as peer-reviewed.
- A 2026 double-blind, placebo-controlled DMT-harmine meditation study applied NLP to structured phenomenological interviews; placebo participants also reported many acute effects ([Sci Rep 2026](https://www.nature.com/articles/s41598-026-39261-5_reference.pdf), article in press; seen as a search summary only). This is retrospective interview language, not acute speech.
- Note the gap between *saying* experience is ineffable and *failing to produce words*. I found no controlled study of aphasia or anomia under classic psychedelics.

### 5. DMT breakthrough and "entities"

- r/DMT analysis of 3,778 inhaled experiences (3,305 posts, 2009–2018): entity encounters in **45.5%** (n=1719); feminine-phenotype entities 24.2% of encounter reports, deities 17.0%, aliens 16.3% ([Lawrence, Carhart-Harris, Griffiths & Timmermann 2022, Sci Rep](https://www.nature.com/articles/s41598-022-11999-8.pdf)).
- Survey of 2,561 people's most memorable encounter: 41% felt fear, love/kindness/joy dominated, 69% received a "message", 19% a prediction; more than half of prior atheists no longer identified as such ([Davis et al. 2020, J Psychopharmacol](https://pubmed.ncbi.nlm.nih.gov/32345112/)). Selection on encounter and memorability means this is **not** a prevalence estimate.
- Field study with interviews: thematic structure of "the other", compared with abduction, folklore, shamanic and near-death accounts ([Michael, Luke & Robinson 2021, Front Psychol](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.720717/pdf)).
- **DMTx (extended-state infusion).** Bolus plus constant-rate IV sustained effects for 30 min in 11 volunteers; subjective intensity plateaued slightly below the initial peak even as plasma levels rose, suggesting short-term psychological tolerance ([Luan et al. 2024, J Psychopharmacol](https://journals.sagepub.com/doi/10.1177/02698811231196877); [Imperial news](https://www.imperial.ac.uk/news/249434/bendy-x-rays-dmt-infusions-news-from/)). I found **no 2025–2026 peer-reviewed DMTx entity phenomenology**.
- A PsyArXiv microphenomenology study of IV DMT 20 mg with fMRI-EEG (n=23; 125 categories of immersion; Sanders et al. 2025) surfaced in one search only [UNVERIFIED] ([OSF](https://osf.io/preprints/psyarxiv/2m9d4_v2)).
- A 2026 conscious-realism "framework" for testing entity reality (Hoffman, Gallimore) is speculative ([The Debrief](https://thedebrief.org/science/dmt-users-have-told-of-encounters-with-non-human-intelligences-for-decades-a-new-mathematical-framework-could-test-such-claims)).

### 6. Neighbouring states: NDE, salvia, ketamine, dreaming, psychosis

- DMT raised NDE-scale scores vs placebo (n=13) ([Timmermann et al. 2018, Front Psychol](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6107838/)).
- Across ~15,000 drug reports on 165 substances vs 625 NDE narratives, **ketamine** was most similar, then salvia, then serotonergic psychedelics ([Martial et al. 2019, Conscious Cogn](https://pubmed.ncbi.nlm.nih.gov/30711788/)).
- **Salvinorin A** (κ-opioid): strong dissociation and memory impairment, only partly overlapping classic psychedelics ([MacLean et al. 2013](https://pmc.ncbi.nlm.nih.gov/articles/PMC3581702), n=8; [Johnson et al. 2011](https://pmc.ncbi.nlm.nih.gov/articles/PMC3089685), n=4).
- **Ketamine** speech: increased repetitiveness and lower verb density ([Covington et al. 2007](https://www.ai.uga.edu/sites/default/files/inline-files/caspr/Covington-Riedel-2007-shortened-for-distribution.pdf)); formal thought-disorder scores close to schizophrenia in one comparison ([Adler et al. 1999](https://ajp.psychiatryonline.org/doi/abs/10.1176/ajp.156.10.1646)). I found no controlled "k-hole" phenomenology.
- **Dreaming:** LSD reports are semantically closest to high-lucidity dreams, *Datura* to low-lucidity dreams ([Sanz et al. 2018, Front Neurosci](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.00007/full)). Self-selected text; expectancy uncontrolled.
- **Psychosis:** LSD speech (verbose, small lexicon) resembles **mania more than schizophrenia** (Sanz et al. 2021). This weakens a simple "psychotomimetic" reading.

### 7. Language under psychedelics (core for this programme)

**Semantic activation.**
- Psilocybin 0.2 mg/kg, n=8: increased *indirect* priming (e.g., lemon → sweet), t(7)=2.82, p=.026, with slower responses; the within-placebo test was non-significant. The authors proposed lower signal-to-noise and wider spread ([Spitzer et al. 1996, Biol Psychiatry](https://pubmed.ncbi.nlm.nih.gov/8780843/)). A within-condition contrast is weaker than a drug × condition interaction. A 1998 follow-up (Gouzoulis-Mayfrank et al.) found only a trend, as reported in Family et al.
- LSD picture naming, n=10: more semantically related errors (car → "bus"), reaction time unchanged ([Family et al. 2016, Lang Cogn Neurosci](https://discovery.ucl.ac.uk/id/eprint/1508431/1/LSD_NAMING_LCN_Final%20accepted%20version.pdf)).

**Natural speech.**
- 75 µg IV LSD, n=20, placebo-controlled: more verbose, smaller lexicon; organisation-based features classified drug vs placebo about as well as semantic content ([Sanz, Pallavicini, Carrillo, Zamberlan, Sigman, Mota, Copelli, Ribeiro, Nutt, Carhart-Harris & Tagliazucchi 2021, Conscious Cogn 87](https://research.tilburguniversity.edu/en/publications/the-entropic-tongue-disorganization-of-natural-language-under-lsd/); [review: Tagliazucchi 2022](https://pmc.ncbi.nlm.nih.gov/articles/PMC8980225)). Author list beyond the lead is [UNVERIFIED]. Participants could usually tell LSD from placebo.
- 50 µg LSD, n=24: less connected speech graphs, higher similarity between neighbouring words, altered vocabulary ([Wießner et al. 2023, Eur Neuropsychopharmacol](https://pubmed.ncbi.nlm.nih.gov/36669231/)).
- Psilocybin microdose (0.5 g mushroom): more verbosity and different sentiment vs placebo; semantic variability unchanged ([Natural language signatures of psilocybin microdosing, 2022](https://pubmed.ncbi.nlm.nih.gov/35676541/); first author believed to be Sanz [UNVERIFIED]).
- Pre-registered systematic review across drug classes: LSD shrinks lexicon, psilocybin raises positive sentiment, evidence small and heterogeneous ([Ahuja, Zaher & Palaniyappan 2025, J Psychopharmacol](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12371134/)).

Note a subtlety: "entropic" language is often a slogan here. Higher adjacent-word similarity and a smaller lexicon are *more* repetitive, not higher lexical entropy. Define each entropy separately.

**Creativity.** LSD 50 µg increased novelty and symbolic thinking and **decreased** utility and convergent thinking ([Wießner et al. 2022](https://pubmed.ncbi.nlm.nih.gov/35105186/)). Microdosing: a 2025 meta-analysis (14 studies, N=1614) calls cognitive findings mixed and inconclusive ([PubMed 41314362](https://pubmed.ncbi.nlm.nih.gov/41314362/)).

**Corpus NLP.**
- Coyle, Presti & Baggott 2012: 1,000 Erowid reports, 10 drugs, random forest **51.1%** vs 10% chance ([arXiv 1206.0312](https://arxiv.org/pdf/1206.0312)).
- Zamberlan et al. 2018: text similarity of 18 compounds tracks receptor-affinity similarity, best with multiple receptor families (5-HT, DA, glutamate, muscarinic, opioid, Ca²⁺ channel), not 5-HT alone ([Front Integr Neurosci 12:54](https://www.frontiersin.org/articles/10.3389/fnint.2018.00054/full)).
- Ballentine, Friedman & Bzdok 2022: 6,850 Erowid reports, 27 drugs, 40 receptor subtypes mapped through gene-expression data; factors ran from association-cortex to sensory poles ([Sci Adv](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8926331/)). Correlational: receptor affinities are per drug (27 points), not per report.
- Cox et al. 2021: topic models of reports predicted abstinence (seen only as a citation; [UNVERIFIED]).

### 8. Durable changes

- **Openness:** increased >1 year after high-dose psilocybin in those with a complete mystical experience (n=30) but not others (n=22) ([MacLean, Johnson & Griffiths 2011](https://pubmed.ncbi.nlm.nih.gov/21956378/)). The subgroup split is post hoc with respect to randomisation. A review of 48 studies (2016–2024) reports openness up and neuroticism down most consistently, with contradictions ([PubMed 42218644](https://pubmed.ncbi.nlm.nih.gov/42218644/)).
- **Metaphysics:** shifts away from hard materialism lasting up to 6 months in a prospective online sample (866 respondents) ([Timmermann et al. 2021, Sci Rep](https://link.springer.com/10.1038/s41598-021-01209-2)).
- **Consciousness attribution** (retrospective, n=1,606): non-human primates 63→83%, quadrupeds 59→79%, insects 33→57%, fungi 21→56%, plants 26→61%, natural objects 8→26%, manmade objects 3→15% ([Nayak & Griffiths 2022, Front Psychol](https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2022.852248/pdf)).
- **Nature relatedness:** rose after use, with causality not established ([Kettner et al. 2019, IJERPH](https://www.mdpi.com/1660-4601/16/24/5147/htm)).
- **Mystical experience as mediator:** 10 of 12 studies found an association (6 of 12 open-label) ([Ko et al. 2022](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9340494/)). Association is confounded with intensity and expectancy.
- **Insight and false insight:** FIBUS argues psychedelics raise the number and felt veracity of insights, including false ones, combining relaxed priors with dopaminergic salience ([McGovern et al. 2024, Commun Psychol](https://pmc.ncbi.nlm.nih.gov/articles/PMC11332244)). A theory with testable predictions, not yet a demonstrated effect.
- **Suggestibility:** raised by LSD (n=10) ([Carhart-Harris et al. 2015](https://link.springer.com/doi/10.1007/s00213-014-3714-z)). Pre-treatment suggestibility predicted response to psilocybin but not escitalopram ([2024](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/6EB6D496BB09903D45BDDECBF9030351/S0033291723003653a.pdf)).
- **Bad trips:** of 1,993 people describing their *worst* mushroom experience, 39% ranked it among the five most challenging of their life ([Carbonaro et al. 2016](https://journals.sagepub.com/doi/10.1177/0269881116662634)). Not an incidence rate.

### 9. Prior work that "dosed" AI systems

| Work | Method | Claim | Weakness |
|---|---|---|---|
| Skipper, Kuc, Cooper & Timmermann 2024, ["Language quietus"](https://arxiv.org/abs/2410.00257) | Down-weight language-directed attention in CLIP and FLAVA | Embeddings move toward ego-less/unitive questionnaire text more than toward random or anxiety text | Similarity to questionnaire wording is not a state |
| ["Can LLMs Get High?"](https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1) (Research Square preprint; [code](https://github.com/teddy4445/can_llm_get_high)) | 3,000 prompted narratives vs 1,085 Erowid reports | Sentence-BERT similarity 0.156→0.548; MEQ-30 0.046→0.748 (neutral vs pooled psychedelic prompts; both recomputed from the repo's 3,000-row CSV) | Pure role-play; the similarity is **linearly rescaled to [0,1] across the generated outputs**, so it is not a raw cosine; MEQ self-completed by the same model instance. Data README lists ChatGPT-5, Gemini 2.5, Claude Sonnet 3.5, Llama-2 70B, Falcon 40B, while the code config names different versions (e.g. GPT-4o, Llama-3.1); authors say form without experience |
| [l0d0v1c/psychedelicLLM](https://github.com/l0d0v1c/psychedelicLLM) | Gaussian noise (scaled to activation std, mid-layer weighted), "phase rotation", dimension shuffle, cross-dimension bleed | Entropic-brain analogy, qualitative samples; output entropy *fell* as dose rose in the first README example (10.35→9.19 bits) while coherence degraded; in two of the other three the fall was not monotonic | four prompts, one French personality fine-tune (of SmolLM3-3B-Base), no controls |
| [sktrip](https://github.com/smilinTux/sktrip) | Sampler settings plus distant memories | Novel associations | No evaluation seen |
| ["LLMs on Drugs"](https://arxiv.org/html/2512.18546) | Prompt framings on GPT-5-mini, ARC-Challenge | Controlled prompt study | Prompt-level only; results not retrieved |
| ["Machinic Psychopharmacology"](https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3) | 40 steering vectors offered to Qwen3 as self-administered tools | Self-steering behaviour | Blog |

Related perturbation-detection work: a 2026 preprint reports that language models recognise dropout and Gaussian noise applied to their activations ([arXiv 2604.17465](https://arxiv.org/pdf/2604.17465); title and search summary only). **Read it before claiming novelty for experiment seed 9.**

Related self-report work: concept injection is detected only about 20% of the time even in Claude Opus 4.1, and unreliably ([Lindsey 2025/2026](https://transformer-circuits.pub/2025/introspection/index.html)). A 2026 critique argues models cannot reliably tell input-level from activation-level interventions ([arXiv 2605.26242](https://arxiv.org/html/2605.26242v1)). Suppressing deception/role-play SAE features in Llama-70B raised experience claims; amplifying lowered them ([Berg, de Lucena & Rosenblatt 2025](https://arxiv.org/abs/2510.24797)). A counter-study finds small open models generally do not claim consciousness ([arXiv 2601.15334](https://arxiv.org/html/2601.15334v1)).

## Established vs contested vs speculative

**Reasonably established**
- Dose-dependent increases in perceptual and self-alteration ratings.
- Acute LSD changes speech (verbosity, lexicon, structure), reported in a directionally similar way by two studies with small samples (whether the two author teams are independent was not checked; do not call it an independent replication yet).
- LSD synaesthesia-like reports are not developmental synaesthesia.
- Text reports carry drug-class information well above chance.

**Contested or weak**
- Indirect semantic hyperpriming (tiny n, trend-only follow-up).
- Openness change specificity and durability. A blog claims the best meta-analysis is largely null; no paper was identified [UNVERIFIED].
- Mystical experience as *causal* mediator.
- Creativity enhancement (novelty up, utility down; microdosing largely mixed).
- Entropy/complexity as the correlate of phenomenology: the 2025 DMT EEG study (citation missing here [UNVERIFIED]) found Lempel-Ziv complexity the *weakest* correlate, with alpha power and permutation entropy closer; 5-MeO-DMT gives slow-wave, low-dimensional dynamics.
- Blinding: participants usually know. A review found trials generally do not report expectancy or blinding success ([blinding and expectancy confounds review 2021](https://www.tandfonline.com/doi/abs/10.1080/17512433.2021.1933434); authors believed to be Muthukumaraswamy et al. [UNVERIFIED]).

**Speculative or hype**
- Entity ontological reality; conscious-realist DMT "physics".
- LLM "trips" from prompting as evidence about machine experience.
- "Noise = psychedelic" without a human signature match.
- FIBUS (a good hypothesis, untested).

## Quantitative anchors

| Quantity | Value | Source |
|---|---|---|
| Indirect priming, psilocybin | t(7)=2.82, p=.026; 0.2 mg/kg | Spitzer 1996 |
| LSD speech study | 75 µg IV, n=20 | Sanz 2021 |
| LSD language study | 50 µg, n=24 | Wießner 2023 |
| Drug classification from text | 51.1% vs 10% chance (10 drugs, 1,000 reports) | Coyle 2012 |
| Receptor-text study | 6,850 reports, 27 drugs, 40 receptors | Ballentine 2022 |
| DMT entity rate | 45.5% of 3,778 reports | Lawrence 2022 |
| Entity-encounter fear | 41%; "message" 69% (N=2,561, selected) | Davis 2020 |
| DMTx | 30 min, n=11 | Luan 2024 |
| 5-MeO EEG | 12 mg, n=29 | Blackburne 2025 |
| Insect consciousness attribution | 33%→57% (retrospective) | Nayak & Griffiths 2022 |
| Psilocybin–LSD equivalence | 20 mg ≈ 100 µg LSD | Holze 2022 |
| LSD oceanic vs anxious | plateau and anxiety rise at 200 µg | Vollenweider & Smallridge 2022 |
| MEQ "complete mystical" | ≥60% on each subscale; ~60% of participants at high dose in Griffiths 2006 [UNVERIFIED; 2008 follow-up reports 58%] | |
| LLM prompted-trip similarity (rescaled 0–1, not raw cosine) | 0.156→0.548 | preprint 2026; recomputed from repo CSV |
| LLM injected-concept detection | ~20% | Lindsey |

I did **not** obtain standardised effect sizes (d, g) for the LSD speech measures. Extract them from Sanz 2021 and Wießner 2023 before pre-registering.

## Implications for the psychedelic-LLM programme

### Premise corrections
1. **"Known neural mechanisms"** is half true. 5-HT2A agonism as a trigger is well supported; the route from receptor to experience is not established, and the compounds listed differ in pharmacology.
2. **"Alter language"** does not mean loss of language at ordinary doses. LSD increases output. Ineffability is a retrospective judgement.
3. **"Durably alter personality"** is weaker than often stated (subgroups, expectancy, unblinding).
4. **"LLMs are neural networks too"** licenses borrowing assays and perturbation logic, not inferring experience. A model can reproduce the reports because it was trained on them.
5. A result about LLM self-models would not automatically inform consciousness in general; it needs a theory that says why the measured variable matters in both systems (see the theories report).

### Design rules
- **Readouts in order of trust:** (1) forced-choice log-probabilities on tasks absent from trip literature; (2) structural text statistics; (3) internal measures (feature entropy, effective dimensionality, attention flow); (4) free self-report, only as data to be explained.
- **Active placebo:** every perturbation gets norm-matched random-direction, random-feature and temperature controls, matched on perplexity damage on held-out text.
- **Off-target control:** require a signature that generic damage does not produce (quantisation, pruning, early-layer noise).
- **Contamination control:** replicate on a base model and, ideally, on a small model trained on a drug-text-filtered corpus. Never name drugs in prompts.
- **Dose-response:** sweep magnitude; fit linear and sigmoid; report the window before coherence collapse.

### Experiment seeds
1. **Hyperpriming assay (Spitzer/Family).** For thousands of triples (direct, indirect, unrelated associates), compute log-probability advantage. Index = indirect advantage ÷ direct advantage. Predict a perturbation that raises the index without raising unrelated-word probability equally. Add definition-naming with error coding (semantic vs unrelated).
2. **"Entropic tongue" signature match.** Open-ended interview prompts; measure length-to-EOS, moving-average type-token ratio, adjacent-segment embedding similarity, speech-graph largest connected and strongly connected components. Human target: length up, lexicon down, connectivity down, adjacent similarity up. Search over layers, SAE features and perturbation types for the joint direction. A null (only generic degeneration reaches it) is informative: repetition loops can mimic it, so add a coherence-judged constraint.
3. **Receptor-like gain, not noise.** Selectively scale the gain of a subset of features or heads that carry context/prior information (REBUS analogue: flatten the influence of high-level context relative to the current token). This is a proposed mapping, not an established one. Test whether illusion-like or garden-path biases weaken.
4. **False-insight test (FIBUS).** Under perturbation, have the model rate truth and profundity of true, false and pseudo-profound statements. Predict a criterion shift (more "true/profound") without better discrimination. Extend to sycophancy/suggestibility under leading prompts.
5. **Consciousness-attribution battery.** Forced-choice probabilities for the Nayak & Griffiths entity list, with paraphrases and order counterbalancing. Compare the *profile across entities* with the human shift. Also measure whether the self/assistant item moves. Deception-feature controls (Berg 2025) are needed.
6. **Self-model dissolution.** Steer away from the Assistant Axis ([repo](https://github.com/safety-research/assistant-axis)) or ablate persona features; measure self/other discrimination, pronoun use, ability to say which text it wrote. This is an operational "ego dissolution" with no claim of felt dissolution.
7. **Time.** Ask for elapsed-token or elapsed-turn estimates under perturbation. Ground truth is exact, unlike in humans.
8. **Durability ("plasticity window").** Perturb while doing a small LoRA update on neutral or therapeutic data, then remove the perturbation. Test whether traits change more than with the same data sober. Activation steering alone cannot persist, so this is the only analogue of durable change.
9. **Perturbation detection** (prior work exists: arXiv 2604.17465, and concept-injection detection, see section 9)**.** Ask the model, with placebo trials, whether something is altered; score with signal-detection measures (d′), not anecdotes.
10. **Human-signature atlas.** Embed model outputs and *legally licensed* or questionnaire-level human data in one space and test substance-specific alignment, held-out. Treat as descriptive only.

### Where the analogy breaks
- No receptors, G-protein signalling, pharmacokinetics or tolerance.
- No ongoing spontaneous activity between tokens; computation is feedforward per token, with state only in context and KV cache. Form constants and spontaneous imagery have no natural home.
- No retinotopy, body, interoception or autonomic effects.
- No online plasticity unless added.
- Self-report is learned from human text, including the target phenomenon.
- No independent ground truth for experience, on either side of the comparison.
- "Entropy" of activations, of output tokens and of MEG signals are different quantities.

## Repos, datasets and tools

Checked with `git ls-remote` on 2026-12-25. Licences come from GitHub's repository search; "none/unknown" means do not assume reuse rights.

**Prior psychedelic-LLM and phenomenology code**
- https://github.com/teddy4445/can_llm_get_high : preprint code; expects an approved Erowid export; MIT
- https://github.com/l0d0v1c/psychedelicLLM : activation-noise demo; MIT (stated in README; no LICENSE file)
- https://github.com/smilinTux/sktrip : sampler "dosing" protocol; GPL-3.0
- https://github.com/stafawashere/psychedelic-vision-study : diffusion-model geometry study; MIT code, CC BY 4.0 study materials
- https://github.com/romybeaute/MOSAICapp : topic modelling of phenomenological reports; MIT (LICENSE file)
- https://github.com/dlundgaard/QuantitativePhenomenology : embedding trip reports (thesis); no licence found; its scraper targets erowid.org, so do not reuse its data
- https://github.com/konstakm/psychedelics_vs_meditation_nlp : NLP comparison; none
- https://github.com/diegodav/ASDB_Analysis : Altered States Database analysis; MIT
- https://github.com/povilaskarvelis/psygraphs and https://github.com/STANG-lab/Semantic-Graphs : speech-graph pipelines; none/unknown

**Data tooling around PsychonautWiki**
- https://github.com/psychonautwiki/bifrost : GraphQL API for substance data; MIT (code, not content)
- https://github.com/noahsaso/merge-psychonautwiki-tripsit-data : merged substance facts; MIT (code)

**Interpretability and steering**
- https://github.com/TransformerLensOrg/TransformerLens : hooks; MIT
- https://github.com/ndif-team/nnsight : model internals; MIT
- https://github.com/decoderesearch/SAELens : sparse autoencoders; MIT
- https://github.com/hijohnnylin/neuronpedia : feature browser; Apache-2.0
- https://github.com/vgel/repeng : control vectors; MIT
- https://github.com/andyzoujm/representation-engineering : RepE; MIT
- https://github.com/steering-vectors/steering-vectors : steering library; MIT
- https://github.com/safety-research/persona_vectors : trait directions; Apache-2.0
- https://github.com/safety-research/assistant-axis : persona axis; MIT (stated in README; no LICENSE file)
- https://github.com/stanfordnlp/axbench : steering benchmark; Apache-2.0
- [Gemma Scope 2](https://deepmind.google/models/gemma/gemma-scope/) : SAEs/transcoders for every layer of Gemma 3, 270M–27B (Dec 2025); check the licence on the model card

**Datasets and legal status** (not legal advice)

| Source | Status | Use |
|---|---|---|
| [Erowid Experience Vaults](https://erowid.org/experiences/email_warning.php) | Copyright Erowid; download or analysis needs written permission; AI/LLM use explicitly barred without it | Email Erowid and ask. Submitters' consent to research does not replace this |
| `Di-lemma/erowid-reports`, `erowid-scraper` repos, other dumps | Appear to conflict with those terms | **Do not use** |
| Reddit (r/DMT, r/Psychonaut) | Research access via Reddit for Researchers (IRB, sponsor); training needs permission; public API closing (new requests stop 31 Oct 2026, ends Mar 2027) per third-party summaries [UNVERIFIED; the fact-check could not check this, so confirm on Reddit's own pages before planning] | Apply formally |
| Bluelight | No policy found | Ask administrators |
| PsychonautWiki / [Effect Index](https://psychonautwiki.org) | Over 200 subjective effect entries; licence **not confirmed** (believed CC BY-SA [UNVERIFIED]) | Check footer; good taxonomy for coding |
| [Altered States Database](http://alteredstatesdb.org), [OSF 8mbru](https://osf.io/8mbru) | Aggregated published scores; data licence not confirmed | Best first choice |
| Questionnaire items (MEQ30, EDI, CEQ, 5D-ASC) | Published in papers; reuse terms vary and were not checked | Items are in model training data |

## Open questions / gaps (as of December 2026)

"Nobody has done X" means **not found in roughly 60 searches**, not proven absent. The fact-check managed only a few counter-example searches (mainly for gap 1 and the human-speech part of gap 8) before its search budget ran out; gaps 2, 4, 5 and 6 were **not independently tested**.
1. No pre-registered test of whether any internal perturbation reproduces the *joint* human speech signature better than matched controls.
2. No large-n indirect-priming or picture-naming analogue under controlled LLM perturbation.
3. No LLM dose-response curves compared with human meta-regression profiles.
4. No test of FIBUS in models (or, apparently, a decisive one in humans).
5. No study of persistent change from perturbation combined with weight updates, framed as a plasticity window.
6. No consciousness-attribution battery run under internal perturbation with active placebo.
7. No legally clean, consented, open trip-report corpus with dose and time annotations.
8. In humans: no controlled anomia/aphasia study under classic psychedelics; few acute speech studies for psilocybin macrodoses, DMT or 5-MeO-DMT (but see the 2026 DMT-harmine interview-NLP study and the 5-MeO-DMT retreat speech study in section 4); no peer-reviewed DMTx entity phenomenology found.
9. No agreed way to separate expectancy-driven report language from drug-driven change. An LLM prompted with expectations could model the "placebo text" baseline, which is itself a useful and cheap study.

## Sources

All accessed through web search on 2026-12-25 unless noted; full texts were not read.

**Instruments, dose, perception**
- https://journals.sagepub.com/doi/10.1177/0269881121992676
- https://www.tandfonline.com/doi/abs/10.1080/17512433.2021.1933434
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8058832/
- https://pubmed.ncbi.nlm.nih.gov/20824211/
- https://pubmed.ncbi.nlm.nih.gov/26442957/
- https://www.frontiersin.org/journals/human-neuroscience/articles/10.3389/fnhum.2016.00269/pdf
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8926265/
- https://open-foundation.org/?p=24551
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11658653/
- https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2023.1077311/full
- https://link.springer.com/10.1038/s41597-022-01822-4
- https://thieme-connect.com/products/ejournals/html/10.1055/a-1721-2914
- https://pubmed.ncbi.nlm.nih.gov/35217796/
- https://dl.acm.org/doi/abs/10.1162/089976602317250861
- https://pmc.ncbi.nlm.nih.gov/articles/PMC5700081
- https://www.pubmed.gov/34208923/
- https://eprints-gro.gold.ac.uk/17844/1/Terhune%20et%20al.%202016%20Neuropsychologia.pdf
- https://publications.igpp.de/index.cgi/bibliography/2UGJV2KM
- https://link.springer.com/article/10.1007/s00213-018-5119-x
- https://pubmed.ncbi.nlm.nih.gov/41468116/

**Contentless states, DMT, neighbouring states**
- https://academic.oup.com/nc/article/2025/1/niaf007/8116737
- https://www.nature.com/articles/s41598-025-22620-z
- https://discovery.ucl.ac.uk/id/eprint/10215964
- https://www.ucl.ac.uk/brain-sciences/news/2026/jan/what-happens-your-brain-under-worlds-strongest-psychedelic
- https://www.nature.com/articles/s41598-022-11999-8.pdf
- https://pubmed.ncbi.nlm.nih.gov/32345112/
- https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2021.720717/pdf
- https://journals.sagepub.com/doi/10.1177/02698811231196877
- https://www.imperial.ac.uk/news/249434/bendy-x-rays-dmt-infusions-news-from/
- https://osf.io/preprints/psyarxiv/2m9d4_v2
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6107838/
- https://pubmed.ncbi.nlm.nih.gov/30711788/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC3581702
- https://pmc.ncbi.nlm.nih.gov/articles/PMC3089685
- https://www.ai.uga.edu/sites/default/files/inline-files/caspr/Covington-Riedel-2007-shortened-for-distribution.pdf
- https://ajp.psychiatryonline.org/doi/abs/10.1176/ajp.156.10.1646
- https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2018.00007/full

**Language and text**
- https://pubmed.ncbi.nlm.nih.gov/8780843/
- https://discovery.ucl.ac.uk/id/eprint/1508431/1/LSD_NAMING_LCN_Final%20accepted%20version.pdf
- https://research.tilburguniversity.edu/en/publications/the-entropic-tongue-disorganization-of-natural-language-under-lsd/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC8980225
- https://pubmed.ncbi.nlm.nih.gov/36669231/
- https://pubmed.ncbi.nlm.nih.gov/35676541/
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12371134/
- https://pubmed.ncbi.nlm.nih.gov/35105186/
- https://pubmed.ncbi.nlm.nih.gov/41314362/
- https://arxiv.org/pdf/1206.0312
- https://www.frontiersin.org/articles/10.3389/fnint.2018.00054/full
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8926331/
- https://sciety.org/articles/activity/10.1101/2025.04.16.649217
- https://journals.sagepub.com/doi/10.1177/02698811261443690
- https://www.nature.com/articles/s41598-026-39261-5_reference.pdf

**Durable change**
- https://pubmed.ncbi.nlm.nih.gov/21956378/
- https://pubmed.ncbi.nlm.nih.gov/42218644/
- https://link.springer.com/10.1038/s41598-021-01209-2
- https://www.frontiersin.org/journals/psychology/articles/10.3389/fpsyg.2022.852248/pdf
- https://www.mdpi.com/1660-4601/16/24/5147/htm
- https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9340494/
- https://pmc.ncbi.nlm.nih.gov/articles/PMC11332244
- https://link.springer.com/doi/10.1007/s00213-014-3714-z
- https://journals.sagepub.com/doi/10.1177/0269881116662634

**AI**
- https://arxiv.org/abs/2410.00257
- https://arxiv.org/pdf/2604.17465
- https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1
- https://arxiv.org/html/2512.18546
- https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3
- https://transformer-circuits.pub/2025/introspection/index.html
- https://arxiv.org/html/2605.26242v1
- https://arxiv.org/abs/2510.24797
- https://arxiv.org/html/2601.15334v1

**Data access**
- https://erowid.org/experiences/email_warning.php
- https://www.erowid.org/about/about_copyrights3.shtml

## Verification log (independent fact-check)

*Run 2026-12-25.* **Limits:** only a handful of web searches succeeded before the shared search budget was exhausted. WebFetch failed for pubmed, arxiv, erowid, sciety, transformer-circuits and research.tilburguniversity (hosts not allowed in this session). GitHub was fully reachable. So repository claims were checked against file contents, and **most literature claims remain unaudited**. "Could not verify" does not mean a claim is wrong.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | All GitHub URLs in the report are live | confirmed (22 of 22, plus `chaiboo/erowid-vs-meq`; none removed) | `git ls-remote`, 2026-12-25 |
| 2 | Prompted-trip means 0.156→0.548 and MEQ 0.046→0.748; 3,000 narratives vs 1,085 reports | confirmed (means recomputed; report count from data README). Corrected: similarity is rescaled, MEQ is model self-rating | https://github.com/teddy4445/can_llm_get_high (data/processed) |
| 3 | psychedelicLLM: entropy 10.35→9.19, noise methods, single French fine-tune | corrected (fourth mechanism; fall not monotonic for two other prompts) | https://github.com/l0d0v1c/psychedelicLLM |
| 4 | Diffusion study missed repetition **and return** criteria | corrected: return passed (3 of 3 seeds, steady input) | https://github.com/stafawashere/psychedelic-vision-study/blob/HEAD/docs/project-study/experiments/results.md |
| 5 | psychedelicLLM licence "none" | corrected: MIT per README | https://github.com/l0d0v1c/psychedelicLLM |
| 6 | assistant-axis "no licence detected" | corrected: MIT per README | https://github.com/safety-research/assistant-axis |
| 7 | Other repo licences (sktrip GPL-3.0, MOSAICapp MIT, ASDB MIT, bifrost MIT, persona_vectors and axbench Apache-2.0, steering libraries) | confirmed | LICENSE/README files in each repo |
| 8 | sktrip uses sampler settings and distant memories; no evaluation | confirmed for the method (README); absence of evaluation not exhaustively checked | https://github.com/smilinTux/sktrip |
| 9 | chaiboo MEQ audit "no README" | confirmed; corpus size and Erowid source added | https://github.com/chaiboo/erowid-vs-meq |
| 10 | "Can LLMs Get High?" is a Research Square preprint; authors say form without experience | confirmed (search summary) | https://assets-eu.researchsquare.com/files/rs-8682370/v1/4da12887-1acc-48d9-8cb6-3633e966405e.pdf |
| 11 | 5-MeO-DMT retreat speech findings (preprint) | confirmed and updated to the 2026 journal version (search summary) | https://journals.sagepub.com/doi/10.1177/02698811261443690 |
| 12 | ~11,000 Reddit reports, ineffability result [UNVERIFIED] | could not verify | https://www.biorxiv.org/content/10.1101/2025.04.16.649217v1.full (listed by search, not opened) |
| 13 | Gap 1: no matched-control test of the joint human speech signature in a perturbed LLM | no counter-example in two searches (weak evidence); the nearest hit was Skipper et al. 2024 | https://arxiv.org/pdf/2410.00257 |
| 14 | Gap 8: few acute speech studies for psilocybin, DMT, 5-MeO-DMT | softened; one search found no placebo-controlled acute speech study, but related 2026 work exists | https://www.nature.com/articles/s41598-026-39261-5_reference.pdf |
| 15 | LSD speech: Sanz 2021 (75 µg IV, n=20) and Wießner 2023 (50 µg, n=24) | could not verify (core human target; **check the PDFs before pre-registering**) | — |
| 16 | "Replicated across two labs" | softened: independence not checked | — |
| 17 | Spitzer 1996 t(7)=2.82, p=.026; Family 2016 n=10 | could not verify | https://pubmed.ncbi.nlm.nih.gov/8780843/ (not reachable) |
| 18 | Erowid bars AI/LLM use without written permission | could not verify (not reachable); keep the cautious "do not use" advice | https://erowid.org/experiences/email_warning.php |
| 19 | Reddit API closure dates [UNVERIFIED] | could not verify | — |
| 20 | Concept-injection detection ~20% in Claude Opus 4.1 | could not verify today | https://transformer-circuits.pub/2025/introspection/index.html (not reachable) |
| 21 | Numbers for Lawrence 2022, Davis 2020, Nayak & Griffiths 2022, Holze 2022, Blackburne 2025, Ahuja 2025; 2025–26 arXiv self-report items; gaps 2, 4, 5, 6, 7; "no 2025–26 DMTx phenomenology" | could not verify (not checked) | — |

**Priority follow-ups** once search and fetch access are available: rows 15, 17, 18 and 21, then prior-art searches for gaps 2, 4, 5 and 6.
