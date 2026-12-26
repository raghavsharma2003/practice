# Psychedelics, December 2026: clinical evidence, regulation, physical effects, risks, and a fact-check of the programme's premises

Domain report 10 of 16. Snapshot date: 2026-12-25.

**How much to trust this report.** Research used web search and GitHub only. Page fetching was blocked by the session's network rules (opb.org, upi.com and biospace.com failed to resolve), so **no paper or press release was read in full**. Claims rest on search-result extracts of the linked pages. Tags:
- unmarked = the extract came from a primary source (journal, regulator, company release)
- **[2°]** = secondary source only (news, law firm, tracker, blog)
- **[UNVERIFIED]** = not confirmed this session

Before quoting any number externally, open the linked source.

**Independent check (2026-12-25): the clinical and regulatory claims are still not independently verified.** The checker's web search budget was exhausted and every non-GitHub page tried failed to resolve. Only GitHub-hosted claims were checked against sources. See the [Verification log](#verification-log-independent-fact-check). Tag **[BK]** = from the checker's training knowledge, not confirmed online.

## TL;DR

- **No classic psychedelic or MDMA is FDA-approved as of 25 Dec 2026.** The leading candidate, Compass's synthetic psilocybin COMP360 for *treatment-resistant* depression (TRD), had its NDA accepted around 23 Dec with priority review; the action date is **4 July 2027**, and FDA says it plans to act early.
- "The USA is legalising psychedelics for depression in 2027" is **wrong as stated**. The realistic best case is one approved product, for one narrow indication, followed by DEA rescheduling of that product only.
- Phase 3 efficacy is now broadly positive (psilocybin, LSD, deuterated psilocin), with placebo-adjusted effects from about 3.6 to 8 MADRS points. All are confounded by functional unblinding.
- Under matched unblinding, psychedelic therapy did **not** beat open-label antidepressants in a 2026 meta-analysis.
- MDMA therapy was rejected by FDA in Aug 2024; a resubmission without a new phase 3 was reported in Aug 2026 [2°].
- "People who could never walk start walking": **no evidence for this.** There are old uncontrolled case reports in *functional* gait disorder and a few spinal-injury anecdotes.
- "On DMT you experience what you experience at death": **not established.** DMT rises in dying rat cortex in one lab's study; nothing shows this in humans, and the phenomenology overlaps only partly.
- "You forget language and all knowledge": **overstated.** High doses can cause transient amnesia and inability to verbalise; I found no evidence of lasting loss of language or semantic knowledge.
- Durability is real for some people for months; median time to a depressive event after one 25 mg dose in a phase 2b was only about 3 months.
- Risks are modest in screened, supervised trials and larger outside them: psychosis/schizophrenia association, HPPD, lithium-seizure signal, ibogaine arrhythmia, 5-HT2B (chronic dosing, unresolved), therapist abuse.
- **"Psychedelics for LLMs" is not a new idea.** Steering-vector "drug" toolkits with placebo arms already exist on GitHub (see Prior projects and Gaps 2–3).
- For the LLM programme, the most transferable asset is the **methodology lesson**: blinding, active placebos, preregistered outcomes, and treating first-person reports as weak evidence.

## Findings

### A. Psilocybin for depression

**Compass COMP360 (TRD).**
- Phase 2b (n=233): 25 mg vs 1 mg, −6.6 MADRS at week 3 ([trial register](https://www.clinicaltrialsregister.eu/ctr-search/trial/2017-003288-36/results); Goodwin et al. 2022, NEJM [citation not re-verified]). Median time to a depression-related event was 92 days (25 mg), 83 days (10 mg), 62 days (1 mg) ([Psychiatrist.com summary](https://www.psychiatrist.com/jcp/long-term-follow-up-study-single-dose-psilocybin-treatment-resistant-episode-major-depressive-disorder/clinical-summary/) [2°]).
- Phase 3 COMP005: 25 mg vs placebo, −3.6 MADRS at week 6 (95% CI −5.7 to −1.5). COMP006: two 25 mg doses vs 1 mg, −3.8 (p<0.001) ([Compass](https://ir.compasspathways.com/News--Events-/news/news-details/2026/Compass-Pathways-Successfully-Achieves-Primary-Endpoint-in-Second-Phase-3-Trial-Evaluating-COMP360-Psilocybin-for-Treatment-Resistant-Depression/default.aspx); [data deck](https://s204.q4cdn.com/927483861/files/doc_presentations/2026/Feb/17/Phase-3-data-presentation-Q1-2026.pdf)).
- Clinically meaningful response (≥25% MADRS drop, a lenient threshold) at week 6: 25% (005), 39% (006). Responders held on average to week 26 ([July 2026 release](https://www.businesswire.com/news/home/20260707713443/en/Compass-Pathways-Announces-Six-Month-Data-from-Second-Phase-3-Trial-Confirming-Rapid-and-Durable-Profile)). Open-label 52-week data showed further benefit from re-dosing ([Compass](https://ir.compasspathways.com/News--Events-/news/news-details/2026/Compass-Pathways-New-52-Week-Topline-Open-Label-Data-from-Phase-3-COMP005-Trial-Demonstrates-Additional-Benefit-from-Another-COMP360-Dose-in-Part-C-Extending-Durability-Out-to-1-Year/default.aspx)).
- Filing: NDA accepted with priority review, goal date 4 July 2027 (a Sunday and US holiday, so expect action on or before Friday 2 July if the date is right; not re-confirmed), national priority voucher, no advisory committee currently planned ([Compass release](https://www.businesswire.com/news/home/20261223456848/en/Compass-Pathways-Announces-FDA-Acceptance-of-COMP360-New-Drug-Application-for-Treatment-Resistant-Depression)).

**Other psilocybin/psilocin depression data.**
- **EPISODE** (Germany, n=144, active placebo): **missed its primary endpoint** (HAMD-17 response at week 6); secondary measures favoured psilocybin; serious reactions included one HPPD case (Mertens et al. 2026, JAMA Psychiatry, [record](https://heibib.ub.uni-heidelberg.de/search/Record/1968487972); [Psychiatric Times](https://www.psychiatrictimes.com/view/investigating-the-effect-of-psilocybin-in-treatment-resistant-depression)). Naturalistic follow-up: sustained response 22.2% at 6 months, 15.9% at 12 ([Psychother Psychosom](https://karger.com/pps/article/doi/10.1159/000552272/949675/Long-Term-Efficacy-of-Psilocybin-with-Adjunct)).
- UK public-health-service feasibility RCT, n=60, favoured psilocybin ([Nature Medicine 2026](https://www.nature.com/articles/s41591-026-04541-0)).
- **Usona uAspire** (MDD, 25 mg vs 5 mg vs placebo, ~240): primary completion 5 Jan 2026 ([NCT06308653](https://clinicaltrials.gov/study/NCT06308653)). I found **no public topline**. A 2 Nov 2026 report that Usona had completed an NDA is unconfirmed by Usona or FDA [2°, UNVERIFIED].
- **Helus HLP003** (deuterated psilocin, adjunct in MDD, n=222): −7.6 MADRS vs placebo at week 6, −7.0 at week 12; three treatment-related serious adverse events, nature undisclosed; topline only ([16 Nov 2026](https://ir.helus.com/news-releases/news-release-details/helus-pharma-announces-positive-topline-results-phase-3-approach)).

### B. LSD (DT120/MM120, Definium, formerly MindMed)

- **Voyage** (GAD, n=214, single 100 µg): −5.4 HAM-A vs placebo at week 12, d=0.81; response 43% vs 16%, remission 14% vs 4% ([release](https://ir.definiumtx.com/news-events/press-releases/detail/243/definium-therapeutics-announces-positive-topline-results-from-phase-3-voyage-study-of-dt120-odt-in-generalized-anxiety-disorder); [HCPLive](https://www.hcplive.com/view/dt120-odt-primary-endpoint--voyage-phase-3-gad-trial)).
- **Panorama** (GAD): −5.1, d=0.64; the 50 µg arm was weaker ([14 Sep 2026](https://www.businesswire.com/news/home/20260914329364/en/Definium-Therapeutics-Announces-Positive-Topline-Results-from-Phase-3-Panorama-Study-of-DT120-ODT-in-Generalized-Anxiety-Disorder)).
- **Emerge** (MDD): −8.1 MADRS at week 6, −7.3 at week 12 ([Psychiatric Times](https://www.psychiatrictimes.com/view/positive-topline-results-from-phase-3-emerge-study-of-dt120-odt-in-major-depressive-disorder)).
- NDA expected 1H 2027; breakthrough designation for depression reported Sep 2026 ([Healio](https://www.healio.com/news/psychiatry/20260921/fda-grants-breakthrough-therapy-designation-for-dt120-odt-in-depression-treatment)).

### C. MDMA for PTSD

- MAPP1: −24.4 vs −13.9 CAPS-5 in completers, d=0.91 ([Mitchell et al. 2021, Nat Med](https://pubmed.ncbi.nlm.nih.gov/33972795/)). MAPP2 (n=104): −23.7 vs −14.8, d=0.7 ([Mitchell et al. 2023, Nat Med](https://www.nature.com/articles/s41591-023-02565-4)).
- June 2024: advisory committee voted 9–2 against on efficacy [BK]. Aug 2024: FDA issued a complete response letter asking for another phase 3 covering durability, safety and bias ([Psychiatric Times](https://psychiatrictimes.com/view/fda-issues-crl-to-lykos-for-mdma-assisted-therapy); [BioSpace](https://www.biospace.com/drug-development/lykos-mdma-assisted-ptsd-therapy-heads-to-fda-after-adcomm-setback)). Three related papers were retracted over ethics violations at a trial site [2°].
- Aug 2026: the successor company, Resilient Pharmaceuticals, reportedly resubmitted **without** a new phase 3 ([HCPLive](https://www.hcplive.com/view/mdma-assisted-therapy-nda-resubmitted-fda-ptsd)). Acceptance and action date not found [UNVERIFIED].
- Methylone (TSND-201): breakthrough designation; phase 3 running to 2027–28 ([NCT07456696](https://www.centerwatch.com/clinical-trials/listings/NCT07456696/an-evaluation-of-the-safety-and-efficacy-of-tsnd-201-for-the-treatment-of-ptsd-empower-1)).

### D. DMT and 5-MeO-DMT

- **SPL026 (IV DMT)**, phase 2a, n=34: −7.4 MADRS vs placebo at 2 weeks (primary); −10.8 at 1 week (Nature Medicine, Feb 2026; [coverage](https://www.psychiatrictimes.com/view/phase-2a-trial-meets-endpoints-for-psychedelic-spl026-to-treat-major-depressive-disorder) [2°]).
- **GH001** (inhaled mebufotenin/5-MeO-DMT): FDA hold lifted Jan 2026; pivotal design not yet agreed ([TechTimes](https://www.techtimes.com/articles/330709/20261113/psychedelic-depression-drug-gh001-gets-initial-fda-feedback-lilly-owned-rival-advances-phase-3-work.htm) [2°]).
- **BPL-003** (intranasal 5-MeO-DMT): breakthrough designation Oct 2025; developer acquired by Eli Lilly (up to $3.8B, reported); company says phase 3 activities began Q2 2026, but no registered phase 3 was listed as of 11 Nov [2°].

### E. Ketamine and esketamine

- Esketamine is the only approved, clinically routine dissociative in this space; monotherapy approval came Jan 2025, under a REMS ([J&J](https://www.jnj.com/innovativemedicine/us/news-center/neuroscience/spravato-esketamine-approved-in-the-u-s-as-the-first-and-only-monotherapy-for-adults-with-treatment-resistant-depression)). Week-4 remission 22.5% vs 7.6% placebo.
- Ketamine given **under surgical anaesthesia** (so patients could not tell) did no better than saline; improvement tracked *believing* one got ketamine ([Lii et al. 2023, Nature Mental Health](https://www.nature.com/articles/s44220-023-00140-x), n≈40). Small, but the single most important design in this literature for separating experience/expectancy from pharmacology.

### F. Ibogaine and veterans

- Cherian et al. 2024 ([Nature Medicine](https://www.nature.com/articles/s41591-023-02705-w)): 30 male special-operations veterans with mostly mild TBI, magnesium-ibogaine, **open-label observational**, large improvements at 1 month. 12-month follow-up reports sustained gains, confounded by further psychedelic use ([Transl Psychiatry 2026](https://www.nature.com/articles/s41398-026-04327-5)).
- Texas awarded $50M to UTHealth Houston and UTMB (Dec 2025) for ibogaine trials ([UTHealth](https://www.uth.edu/news/story/uthealth-houston-in-collaboration-with-utmb-health-awarded-50-million-by-the-state-of-texas-to-lead-ibogaine-clinical-trials)); the private-partner plan was dropped in 2026 [2°].
- FDA cleared an IND for noribogaine (April 2026) and sought public comment on ibogaine trial design (Oct–Nov 2026) ([Applied Clinical Trials](https://www.appliedclinicaltrialsonline.com/view/fda-seeks-public-input-early-phase-clinical-trial-design-ibogaine) [2°]). Federally funded early studies announced ([Reuters via Yahoo](https://www.yahoo.com/news/us/articles/us-advances-first-government-funded-144706753.html)).

### G. Addiction, OCD, anorexia, end-of-life

| Condition | Best evidence found | Main caveat |
|---|---|---|
| Smoking | Psilocybin+CBT vs patch+CBT, n=82: 6-month prolonged abstinence 40.5% vs 10.0%, OR 6.12 ([JAMA Netw Open 2026](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2846155)) | open-label pilot |
| Alcohol | n=95: heavy drinking days 9.7% vs 23.6% over 32 weeks ([Bogenschutz et al. 2022, JAMA Psychiatry](https://pubmed.ncbi.nlm.nih.gov/36001306/)) | ~90% guessed allocation [2°] |
| Cocaine | RCT vs active placebo, positive ([JAMA Netw Open 2026](https://doi.org/10.1001/jamanetworkopen.2026.11029)) | numbers not retrieved |
| OCD (treatment-resistant) | n=28, one dose vs niacin: responders at 1 week 69% vs 0%; held to 12 weeks ([Yale](https://communications.yale.edu/sites/default/files/2026-03/Just-one-dose-of-psilocybin-can-produce-rapid-reductions-in-symptoms-of-obsessive-compulsive-disorder-Yale%20-study-finds.pdf)) | tiny; one serious adverse event |
| Anorexia | open-label phase 1 ([Peck et al. 2023, Nat Med](https://link.springer.com/10.1038/s41591-023-02455-9)); single-arm pilot n=21 ([Imperial 2026](https://www.imperial.ac.uk/news/articles/2026/psilocybin-therapy-shows-potential-as-a-treatment-for-anorexia-nervosa-in-small-trial/)) | no RCT found |
| End-of-life distress | Griffiths 2016; Ross 2016 (J Psychopharmacol) [UNVERIFIED this session]; Canada's access programme explicitly covers it | old, small, crossover |

### H. Neurological and pain conditions

- **Cluster headache:** pilot RCT (n=16) not significant vs placebo (d=0.69); blinded extension (n=10) about 50% fewer attacks ([Schindler et al. 2024, J Neurol Sci](https://www.jns-journal.com/article/S0022-510X(24)00128-X/abstract)). Not proven.
- **Phantom limb pain:** one case with mirror feedback ([Ramachandran et al. 2018, Neurocase](https://www.unboundmedicine.com/medline/citation/29764303/Relief_from_intractable_phantom_pain_by_combining_psilocybin_and_mirror_visual-feedback_(MVF).)); placebo-controlled safety pilot n=9, 5 on drug ([2026](https://pubmed.ncbi.nlm.nih.gov/42567236/)). No efficacy result.
- **Fibromyalgia:** open-label n=5 ([pilot](https://pmc.ncbi.nlm.nih.gov/articles/PMC11958999/)).
- **Parkinson's:** open-label n=12, 10 mg then 25 mg ([Bradley et al. 2025, Neuropsychopharmacology](https://doi.org/10.1038/s41386-025-02097-0)). The abstract-level finding is *no worsening* on MDS-UPDRS; the [UCSF release](https://www.ucsf.edu/news/2025/04/429906/how-magic-mushrooms-could-help-parkinsons-disease-patients) describes motor improvement. Treat motor gain as a hypothesis; a larger RCT (~100) is under way.
- **Stroke:** animal work only for efficacy. A small human safety trial of psilocybin plus physiotherapy (PHATHOM, [NCT07053917](https://www.stellatrials.com/trials/NCT07053917)) runs to 2027.

### I. Regulation, December 2026

**US federal.**
- **Executive Order 14401**, 18 April 2026 ([Federal Register entry](https://regulations.justia.com/regulations/fedreg/2026/04/22/2026-07907.html); [NPR](https://www.npr.org/2026/04/18/nx-s1-5789859/psychedelic-treatments-mental-health)): priority vouchers for breakthrough-designated psychedelics, a Right-to-Try pathway including ibogaine, $50M, and DEA scheduling review *after* successful phase 3 and FDA approval. It legalises nothing.
- FDA vouchers issued 24 April 2026 to Compass, Usona and Transcend [2°].
- **FDA final guidance** on psychedelic trials (July 2026): two monitors for the whole session; functional unblinding treated as a central threat; active or low-dose comparators, central blinded raters, expectancy measures, ~12-month follow-up ([Federal Register](https://public-inspection.federalregister.gov/2026-14158.pdf); [K&S summary](https://www.kslaw.com/Insights/Articles/FDA%E2%80%99s-New-Psychedelic-Drug-Guidance-Paves-a-Path-to-Approval-While-Setting-a-High-Evidentiary-Bar) [2°]).
- **Scheduling:** approval does not itself move a drug out of Schedule I; DEA must act, likely for the approved product only. Mushrooms and bulk psilocybin would stay Schedule I ([NPR, 22 Dec](https://www.npr.org/2026/12/22/nx-s1-6079926/dea-has-to-reschedule-psychedelics-after-an-fda-decision); [NPR, 23 Dec](https://www.npr.org/2026/12/23/nx-s1-6088899/psilocybin-mdma-dea-schedule)).
- A separate petition to move psilocybin to Schedule II has been with HHS since Aug 2025, with no published outcome ([Forbes](https://www.forbes.com/sites/ajherrington/2025/08/23/dea-forwards-psilocybin-rescheduling-petition-to-hhs-for-review/) [2°]).
- **VA:** says it is in 20 active psychedelic trials; launched a psilocybin TRD trial ([PIVOT](https://news.va.gov/press-room/va-launches-psilocybin-trial-for-veterans-with-treatment-resistant-depression/)) and an MDMA PTSD+alcohol trial, ~80 veterans ([VA](https://news.va.gov/press-room/va-launches-mdma-assisted-mental-health-therapy-trial/)). Clinical use only after approval.

**States** (none of this is federal legality).
- **Oregon:** regulated adult service centres; ~5,935 client-visits counted in 2025 (returning clients may be double-counted), falling to 952 in Q1 2026 ([Frontiers](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2026.1777387/full); [outcomes, JAMA Netw Open 2026](https://pmc.ncbi.nlm.nih.gov/articles/PMC13491119/)).
- **Colorado:** licensed healing centres, about 46–48 by late 2026 (counts vary) [2°].
- **New Mexico:** medical psilocybin programme (2025 law); initial access targeted for end-2026, statutory deadline end-2027; enrolment not yet open on 23 Dec [2°].
- Virginia has a trigger to reschedule an FDA-approved psilocybin product; Connecticut and New Jersey run pilots [2°].

**Elsewhere.**
- **Australia:** Authorised Prescriber access since July 2023 (MDMA for PTSD, psilocybin for TRD). 71 MDMA and 69 psilocybin approvals to Aug 2026; 104 patients given MDMA in 1H 2026 ([TGA FOI](https://www.tga.gov.au/sites/default/files/2026-09/FOI%2027-3566%20-%20Documents.pdf); figures read through a garbled extract [UNVERIFIED]).
- **Czechia:** medical psilocybin lawful from 1 Jan 2026, restricted to specialists at approved facilities ([France24](https://www.france24.com/en/live-news/20251210-czechs-greenlight-magic-mushroom-use-from-2026)).
- **Germany:** compassionate use for TRD since July 2025, two sites ([Lancet Psychiatry](https://www.thelancet.com/journals/lanpsy/article/PIIS2215-0366(25)00277-9/abstract)).
- **New Zealand:** one psychiatrist authorised to prescribe psilocybin, June 2025 ([Ministry of Health](https://www.health.govt.nz/news/new-zealand-psychiatrist-granted-approval-to-prescribe-psilocybin)).
- **Canada:** case-by-case Special Access Program since Jan 2022.
- **Switzerland:** case-by-case limited medical use; MDMA/LSD since 2014, psilocybin since 2021 ([review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12341733)).

### J. Durability

- **Depression:** months for a subset. Contrast Gukasyan et al. 2022 ([J Psychopharmacol](https://pubmed.ncbi.nlm.nih.gov/35166158/); n=24 completers, 75% response and 58% remission at 12 months, unblinded follow-up) with the TRD data above (median ~3 months to an event; EPISODE 15.9% sustained at 12 months). A 5-year follow-up (n=24) reports two-thirds in remission ([OSU](https://news.osu.edu/depression-remission-endures-5-years-after-psilocybin-trial/)); uncontrolled, other treatments allowed.
- **Personality:** a review of 48 studies (only 14 experimental) finds mostly higher Openness and lower Neuroticism ([review](https://www.researchgate.net/publication/415712333_Psychedelic-Induced_Changes_in_Personality_Traits_A_Systematic_Review)). The classic healthy-volunteer openness finding (MacLean et al. 2011) is widely cited but I did not verify replication status [UNVERIFIED].
- A 10/25 mg healthy-volunteer study found some values/well-being measures still raised at day 85 ([Kerr-Gaffney et al. 2026](https://journals.sagepub.com/doi/10.1177/02698811251408769)).

### K. Physical effects and risks

- **Acute physiology:** headache, nausea, dizziness, raised blood pressure; serious events rare, none in healthy volunteers in a review of 114 studies, 3,504 participants ([Hinkle et al. 2024, JAMA Psychiatry](https://jamanetwork.com/journals/jamapsychiatry/fullarticle/2822968)). Trials exclude many high-risk people, so this does not generalise. The same review reports serious adverse events in about 4% of participants with pre-existing neuropsychiatric disorders [BK], so "rare" should not be read as applying to patients.
- **Psychosis/schizophrenia:** Ontario cohort (~9.2M): ED visit for hallucinogen use associated with 21-fold schizophrenia risk unadjusted, 3.5-fold adjusted; observational, category includes dissociatives ([Myran et al. 2024, JAMA Psychiatry](https://www.ices.on.ca/news-releases/psychedelic-use-linked-to-increased-risk-of-schizophrenia-study-finds/)).
- **HPPD:** no good prevalence estimate. Figures range from "rare" (~1 in 50,000 for the chronic type) to 4.2% with HPPD-like symptoms ([review](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC8385145/); [2025 treatment review](https://www.ovid.com/jnls/hrpjournal/fulltext/10.1097/hrp.0000000000000439~pharmacological-treatment-of-hallucinogen-persisting?an=00023727-202509000-00002)). One case occurred in EPISODE.
- **Lithium:** 47% of 62 online lithium+psychedelic reports involved seizures vs none of 34 lamotrigine reports ([Nayak et al. 2021](https://pubmed.ncbi.nlm.nih.gov/34348413/)). Self-selected reports; treat as a serious signal.
- **Ibogaine:** QT prolongation and torsades-linked deaths ([Koenig & Hilber 2015](https://pmc.ncbi.nlm.nih.gov/articles/PMC4382526)).
- **Cardiac 5-HT2B:** theoretical valvulopathy risk with chronic repeated dosing. Mouse microdosing LSD showed no damage ([2025](https://pubs.acs.org/aptsfn/article/8/11/3923/3733146/Assessing-the-Potential-Cardiovascular-Risk-of)); no long-term human echocardiography. Unresolved.
- **5-MeO-DMT:** "reactivations" (flashback-like) reported in naturalistic use ([exploratory analysis](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9745201/)); incidence unreliable.
- **Suggestibility and false insight:** psychedelics appear to raise suggestibility and the felt certainty and significance of ideas; direct false-memory studies are few and mostly null (ayahuasca, MDMA) ([Psychopharmacology 2026](https://link.springer.com/article/10.1007/s00213-026-07076-x); [Doss et al. 2025](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11967096/)).
- **Abuse in therapy:** a MAPS phase 2 participant was abused by a trial therapist; settled 2019 ([CBC](https://www.cbc.ca/news/canada/british-columbia/bc-sexual-abuse-psychedelic-therapy-1.5953480)). FDA now requires a second monitor.

### L. Methodology

- **Functional unblinding** is near-universal: a JAMA Psychiatry evaluation reports blinding failure above 90% in many psilocybin, LSD and ayahuasca studies, with no control strategy reliably fixing it ([record](https://www.scilit.com/publications/cc8115837dfa11a6565a0295a7b190f5) [2°]). Only 29.5% of 112 psychedelic RCTs assessed blinding at all [2°].
- **Equal-unblinding meta-analysis** (Szigeti, Williams et al. 2026, JAMA Psychiatry): 8 psychedelic studies (n=249) vs 16 open-label antidepressant trials (n=7,921): difference ≈0.3 HAM-D, not significant ([Medscape](https://www.medscape.com/viewarticle/mixed-results-psilocybin-blinding-concerns-remain-2026a10008id); [OPEN](https://open-foundation.org/articles/psychedelics-vs-antidepressants-meta-analysis) [2°]). This does not show zero drug effect; it shows the headline advantage could be largely a design artefact.
- **Self-blinding microdosing** (n=191 completers): placebo improved as much ([Szigeti et al. 2021, eLife](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC7925122/)).
- **Causal-inference remedies** for unmasking have been proposed ([Loewinger et al.](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12709464/)).
- Muthukumaraswamy et al. 2021 on blinding and expectancy is the standard methods citation [UNVERIFIED this session].
- Phase 3 comparator differences (inert placebo vs 1 mg vs 5 mg) make cross-trial effect sizes non-comparable. Company toplines are not peer-reviewed.

## Fact-check of the user's statements

### 1. "The USA is legalising psychedelics for depression from next year (2027)"

**Verdict: false as stated; a narrow version is plausible.**
- What may happen: FDA approves COMP360 (by 4 July 2027, possibly earlier) for **treatment-resistant** depression; DEA then reschedules **that product**; it is given in supervised sessions with two monitors.
- What will not follow: legal mushrooms, legal DMT/LSD possession, or access for ordinary depression from that approval.
- Approval is not guaranteed. FDA rejected MDMA in 2024.
- Other possible later approvals: LSD (filing expected 2027, decision later), MDMA resubmission, possibly Usona for MDD.
- State programmes (Oregon, Colorado, New Mexico) already exist or are starting and are not federal legalisation.

Suggested wording: "The FDA may approve a psilocybin medicine for treatment-resistant depression in 2027."

### 2. "People who could not walk their whole life start walking after psychedelic therapy"

**Verdict: no evidence.** I found no documented case of lifelong inability to walk reversed.

What exists:
- **Functional (conversion) gait disorder:** old reports, including a 1961 case of a 17-year-old who recovered after intramuscular psilocybin. A systematic review counted 26 functional neurological disorder patients with 69% showing some improvement: uncontrolled, decades old, publication-biased ([Stewart et al. 2020](https://bpspubs.onlinelibrary.wiley.com/doi/10.1002/prp2.688)). In these conditions the motor hardware is largely intact. A psilocybin fMRI study is registered/protocolled ([PsiFUND](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11450546/)).
- **Spinal cord injury:** anecdotes, e.g. an athlete with an *incomplete* injury reporting regained movement ([Outside](https://www.outsideonline.com/podcast/psychedelics-helped-paralyzed-athlete-walk-again/)). No trial.
- **Stroke:** animal plasticity data and a small safety trial; no human efficacy.
- **Parkinson's:** n=12 open-label; not a restoration of walking.

The defensible claim: "Psychedelics may modulate functional neurological symptoms and, speculatively, open plasticity windows useful for rehabilitation."

### 3. "On DMT you live your whole life / experience what you experience at death"

**Verdict: unsupported as fact; partial phenomenological overlap.**
- **Rat data:** brain DMT rose after induced cardiac arrest ([Dean et al. 2019, Sci Rep](https://www.nature.com/articles/s41598-019-45812-w)). No human measurement shows a DMT surge at death. Whether endogenous DMT reaches psychoactive levels is disputed; a later rat study reportedly found no naturally occurring brain DMT ([news report](https://neurosciencenews.com/endogenous-dmt-brain-serotonin-30131/) [2°; paper not checked]).
- **Dying brain:** gamma surges occurred in 2 of 4 dying ICU patients ([Xu et al. 2023, PNAS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10175832/)). This says nothing about DMT or about what was experienced.
- **Phenomenology:** DMT raises near-death-experience scale scores ([Timmermann et al. 2018](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6107838/)), but a 2025 comparison found five classic NDE features entirely absent from DMT reports ([Michael et al. 2025](https://www.frontiersin.org/articles/10.3389/fpsyg.2025.1532937/full)). Across ~15,000 drug reports and 625 NDE narratives, **ketamine** was closest ([Martial et al. 2019](https://orbi.uliege.be/handle/2268/231971)).
- **Life review:** reported as rare in DMT accounts. Timelessness appeared in only about 4% of ~3,300 Reddit DMT posts ([Lawrence et al. 2022](https://www.nature.com/articles/s41598-022-11999-8.pdf?origin=ppub)). I found no study of "living a whole lifetime"; anecdotes exist [UNVERIFIED frequency].
- The current neurobiological NDE model (NEPTUNE, [Martial et al. 2025, Nat Rev Neurol](https://orbi.uliege.be/bitstream/2268/330124/1/s41582-025-01072-z_Nature.pdf)) is explicitly theoretical and contested.

### 4. "You forget language and all knowledge"

**Verdict: overstated.**
- Classic psychedelics dose-dependently impair memory encoding and working memory, and outcomes vary by task ([review of acute memory effects](https://pubmed.ncbi.nlm.nih.gov/33420592/); [Kase et al. 2026](https://journals.sagepub.com/doi/10.1177/02698811251412012)).
- At high 5-MeO-DMT doses some people have memory gaps of minutes or cannot put the experience into words ([2025, Sci Rep](https://www.nature.com/articles/s41598-025-22620-z); [Neurosci Conscious 2025](https://academic.oup.com/nc/article/2025/1/niaf007/8116737)).
- LSD changes language statistics (vocabulary, semantic similarity) up to 24 h; it does not erase language ([study](https://www.sciencedirect.com/science/article/abs/pii/S0924977X22009312)).
- I found no report of persistent loss of language or semantic knowledge in the trial literature.

"Temporarily cannot access or express" is defensible; "forgets all knowledge" is not.

### 5. Implicit premise: "radically and durably alter self, personality, bodily function through known neural mechanisms"

- *Radically, acutely:* yes.
- *Durably:* sometimes, modestly, with weak causal attribution.
- *Bodily function:* mainly transient autonomic effects.
- *Known mechanisms:* 5-HT2A is well supported for classic psychedelics; the chain from receptor to self-model change is **not** known. MDMA, ketamine and ibogaine are different pharmacologies and should not be pooled.

## Established vs contested vs speculative

**Established**
- Classic psychedelics produce large, dose-dependent acute changes in perception, affect and self-experience.
- Short-term symptom improvement in depression/anxiety trials exceeds control arms as measured.
- Blinding usually fails.
- Acute BP rise, nausea, headache; safety in screened supervised settings is reasonably good.

**Contested**
- How much of the benefit is pharmacology vs expectancy plus therapy.
- Whether the subjective experience is necessary (mystical-experience correlations, e.g. [OCD secondary analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC13595428), are confounded with dose and unblinding; ketamine-under-anaesthesia cuts the other way).
- Durability beyond ~6 months.
- Lasting personality change.
- Endogenous DMT's function.

**Speculative or hype**
- DMT-at-death as explanation for NDEs.
- Reversal of paralysis; neuroregeneration in humans.
- Mass legalisation.
- "Psychedelics prove something about consciousness in general."

**Replication picture:** EPISODE missed its primary; microdosing benefits mostly vanish under blinding ([2026 trials](https://www.sciencedirect.com/science/article/pii/S0028390825004307)); large phase 3 effects for COMP360 are smaller than early open-label results; several other phase 3s are positive but topline only.

## Quantitative anchors

| Item | Number |
|---|---|
| COMP005 / COMP006 placebo-adjusted MADRS, wk 6 | −3.6 / −3.8 (vs 1 mg) |
| COMP360 phase 2b, wk 3 | −6.6 |
| HLP003, wk 6 | −7.6 |
| DT120 Voyage / Panorama HAM-A wk 12 | −5.4 (d=0.81) / −5.1 (d=0.64) |
| DT120 Emerge MADRS wk 6 | −8.1 |
| SPL026 DMT, wk 2 | −7.4 |
| MDMA MAPP1 / MAPP2 | d=0.91 / 0.7 |
| Smoking 6-month abstinence | 40.5% vs 10.0% |
| Heavy drinking days | 9.7% vs 23.6% |
| Blinding failure | often >90% |
| Equal-unblinding gap vs antidepressants | ≈0.3 HAM-D |
| Median time to depressive event, 25 mg (2b) | 92 days |
| Schizophrenia HR after hallucinogen ED visit | 3.5 adjusted |

## Implications for the psychedelic-LLM programme

**Transfer the trial methodology. This is the part that carries over best.**
1. **"Functional unblinding" exists for LLM experiments.** A steered or noised model's output betrays its condition to graders (human or LLM). Use graders blind to condition, on outputs matched for fluency/perplexity, and report grader guess accuracy.
2. **Active placebo.** Compare a targeted intervention (a specific SAE feature or direction) with norm-matched random directions and with other semantic features at equal KL divergence from baseline. Without this, "psychedelic effects" are just damage.
3. **Expectancy control.** Prompting a model that it is tripping yields psychedelic-style prose: the [Can LLMs Get High?](https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1) preprint reports MEQ-style scores rising from 0.046 to 0.748 from prompting alone. Cross factorially: prompt (says drugged / says sober / silent) × intervention (real / sham). This is the LLM version of the balanced-placebo design, which exists for alcohol and other drugs in humans but is hard to run with psychedelics because participants can tell.
4. **The anaesthesia design has an exact analogue.** Intervene during a span whose outputs the model never sees (masked KV cache or hidden reasoning), then test later behaviour. This separates direct state change from the model reading its own strange text. Position-indexed KV-cache steering already exists in [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering), so reuse or cite it.
5. **Dose–response and pharmacokinetics.** Sweep intervention strength and apply it for N tokens then withdraw. Measure hysteresis: does behaviour return to baseline once the perturbation stops? Persistence can only live in the context/KV cache unless weights change, which makes "integration" experimentally separable.
6. **Durability.** Contrast activation steering (acute) with small weight edits or fine-tuning on the model's own altered outputs (lasting). Report relapse curves, not just post-test means.
7. **Candidate measures:** output and hidden-state entropy; self-reference and first-person rates; self-knowledge calibration; accuracy on language and factual probes (tests "forgetting"); sycophancy and belief-updating (suggestibility); confidence in false "insights" (certainty rising while accuracy falls).

**Experiment seeds**
- *Certainty–accuracy dissociation:* find perturbations that raise expressed profundity/confidence while lowering verifiability. Human analogue: false insight.
- *Selective vs global forgetting:* which layers/features disrupt access to knowledge while keeping fluent speech?
- *Report faithfulness:* inject a known feature and ask the model to report changes; score against ground truth. **Not new as such:** concept-injection introspection ([Lindsey 2025](https://transformer-circuits.pub/2025/introspection/index.html); [mechanisms code](https://github.com/safety-research/introspection-mechanisms)) and drug-guessing with placebo arms ([llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering)) already do this. The open part is narrower: content-free perturbations, and exact activation-level ground truth about what changed, which human studies lack.
- *Rigid-prior test (REBUS-like):* does perturbation reduce anchoring on a wrong in-context premise more than equal-KL noise does?

**Where the analogy breaks**
- LLMs have no 5-HT2A receptors; "a dose" is an experimenter's choice, not a pharmacology.
- No body: no analogue of nausea, blood pressure or motor function; do not claim one.
- No continuous self across sessions without memory; no sleep or consolidation.
- Models are trained on trip reports, so fluent psychedelic description is **expected** and is weak evidence about experience.
- Clinical endpoints (depression) have no validated LLM counterpart.
- One toy project injecting noise saw output entropy lower at the top "dose" than at zero in all four of its prompts (10.35→9.19, 10.00→9.34, 9.73→9.15, 10.11→9.30 bits; not monotonic, output degraded, no statistics: [psychedelicLLM](https://github.com/l0d0v1c/psychedelicLLM)), a warning against assuming perturbation equals the entropic-brain effect.

## Repos, datasets and tools

All repository URLs below answered `git ls-remote` on 2026-12-25. Licences come from GitHub metadata or the LICENSE file; "not checked" means I did not confirm it.

**Prior psychedelic-LLM and psychedelic-literature projects**
- https://github.com/teddy4445/can_llm_get_high : code and per-run scores for the prompting study above (MIT). The committed CSV reproduces MEQ 0.046 neutral vs 0.748 psychedelic. Note the MEQ is filled in by the same model role-playing the narrator.
- https://github.com/l0d0v1c/psychedelicLLM : activation noise/rotation "doses" on a French model; exploratory (no licence file found).
- https://github.com/smilinTux/sktrip : sampler-parameter "trip" protocol; hobby project (GPL-3.0).
- https://github.com/dcr-unibe-ch/PsyNamic : BERT-based living review of psychedelic psychiatry trials (no licence listed).

**Closer prior art (added by the fact-check; READMEs and file contents checked, results not reproduced)**
- https://github.com/cneckar/neuromod-llm-poc : "neuromodulation packs" including LSD and psilocybin (steering plus sampling and attention changes), a questionnaire adapted from the 5D-ASC (PDQ-S), random-direction placebo, dose-response code (MIT). Its "double-blind" and effect claims are the author's own.
- https://github.com/UKGovernmentBEIS/llm-self-steering : 40 "drug" steering vectors (incl. `lsd`, `mdma`, `ego_death`) on Qwen3-8B/32B, with placebo arms for free choice and drug guessing (no licence file seen).
- https://github.com/nhasseilyas2-jpg/LLM-Drug : dose-controlled runtime perturbation in patched llama.cpp with placebo, noise-floor arm, dose-response sweeps and optional blind judge (MIT).
- https://github.com/safety-research/introspection-mechanisms : detection and identification of injected concepts.

**Intervention and interpretability tooling**
- https://github.com/TransformerLensOrg/TransformerLens : hooks and activation patching (MIT).
- https://github.com/decoderesearch/SAELens : SAE training and loading (MIT).
- https://github.com/hijohnnylin/neuronpedia : feature browser and steering (Apache-2.0).
- https://github.com/ndif-team/nnsight : interventions on large models (MIT).
- https://github.com/stanfordnlp/pyvene : declarative interventions (Apache-2.0).
- https://github.com/andyzoujm/representation-engineering : RepE (MIT).
- https://github.com/vgel/repeng : control vectors (MIT).
- https://github.com/ZJU-REAL/EasySteer : steering framework (Apache-2.0).
- https://github.com/PaulPauls/llama3_interpretability_sae : end-to-end Llama 3.2 SAE pipeline (MIT).
- https://github.com/OpenMOSS/Llamascopium : SAE training and analysis (MIT per `pyproject.toml`).
- https://github.com/FailSpy/abliterator : direction ablation (MIT).

**Human data** (both datasets declare CC0 in `dataset_description.json`)
- https://github.com/OpenNeuroDatasets/ds006072 : psilocybin precision fMRI ([Scientific Data](https://www.nature.com/articles/s41597-025-05189-0)).
- https://github.com/OpenNeuroDatasets/ds003059 : LSD multimodal imaging ([OpenNeuro](https://openneuro.org/datasets/ds003059/versions/1.0.0)).
- Erowid trip reports are widely used but have redistribution restrictions [UNVERIFIED terms].

## Open questions and gaps (as of Dec 2026)

Each "nobody has" below means "my searches found none", not proof of absence.
1. No adequately powered trial has factorially separated drug, expectancy and subjective experience (for example a full psychedelic dose under amnestic sedation in depression). A small healthy-volunteer pilot has co-administered midazolam with psilocybin to disrupt memory of the experience (Nicholas et al. 2024, Translational Psychiatry [BK]), so the idea itself is not new.
2. **Partly taken.** LLM work with internal "drug" interventions, placebo or random-vector controls, dose sweeps and altered-state questionnaires exists ([neuromod-llm-poc](https://github.com/cneckar/neuromod-llm-poc); also [LLM-Drug](https://github.com/nhasseilyas2-jpg/LLM-Drug), [llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering)). What may remain open: a study that combines *content-free* perturbations (no trip vocabulary in the vectors), matched-impairment controls, verified blind grading and preregistration, and survives peer review. No such study was identified, but the check could not search.
3. **Partly taken.** Introspective reports have been tested against known injected perturbations, including drug-labelled ones with placebo arms ([llm-self-steering](https://github.com/UKGovernmentBEIS/llm-self-steering)) and concept injection ([introspection-mechanisms](https://github.com/safety-research/introspection-mechanisms)). Only a content-free, receptor-inspired version may be open.
4. No controlled human trial for functional motor paralysis with objective motor endpoints.
5. No human measurement of DMT around death.
6. No modern prevalence estimate of HPPD with a proper denominator.
7. No long-term human cardiac-valve data for repeated dosing.
8. Little controlled work on *what knowledge* is inaccessible during peak states and how fast it returns.
9. Durability beyond 12 months under randomised conditions is absent.

## Sources

All sources are linked inline next to the claims they support. Principal ones:
- Compass NDA acceptance: https://www.businesswire.com/news/home/20261223456848/en/Compass-Pathways-Announces-FDA-Acceptance-of-COMP360-New-Drug-Application-for-Treatment-Resistant-Depression
- Compass phase 3: https://ir.compasspathways.com/News--Events-/news/news-details/2026/Compass-Pathways-Successfully-Achieves-Primary-Endpoint-in-Second-Phase-3-Trial-Evaluating-COMP360-Psilocybin-for-Treatment-Resistant-Depression/default.aspx
- Definium: https://ir.definiumtx.com/news-events/press-releases/detail/243/definium-therapeutics-announces-positive-topline-results-from-phase-3-voyage-study-of-dt120-odt-in-generalized-anxiety-disorder
- Helus: https://ir.helus.com/news-releases/news-release-details/helus-pharma-announces-positive-topline-results-phase-3-approach
- EO 14401: https://regulations.justia.com/regulations/fedreg/2026/04/22/2026-07907.html
- FDA guidance notice: https://public-inspection.federalregister.gov/2026-14158.pdf
- NPR on scheduling: https://www.npr.org/2026/12/22/nx-s1-6079926/dea-has-to-reschedule-psychedelics-after-an-fda-decision
- Cherian 2024: https://www.nature.com/articles/s41591-023-02705-w
- Mitchell 2023: https://www.nature.com/articles/s41591-023-02565-4
- Lii 2023: https://www.nature.com/articles/s44220-023-00140-x
- Hinkle 2024: https://jamanetwork.com/journals/jamapsychiatry/fullarticle/2822968
- Dean 2019: https://www.nature.com/articles/s41598-019-45812-w
- Xu 2023: https://pmc.ncbi.nlm.nih.gov/articles/PMC10175832/
- Martial 2025: https://orbi.uliege.be/bitstream/2268/330124/1/s41582-025-01072-z_Nature.pdf
- Stewart 2020: https://bpspubs.onlinelibrary.wiley.com/doi/10.1002/prp2.688
- Can LLMs Get High: https://sciety.org/articles/activity/10.21203/rs.3.rs-8682370/v1

## Verification log (independent fact-check)

Checked 2026-12-25.

**Limits.** No web search was possible (shared budget exhausted on every attempt). WebFetch failed with DNS errors for businesswire.com, federalregister.gov, npr.org, ir.helus.com, clinicaltrials.gov, hcplive.com and sciety.org, so further non-GitHub fetches were stopped. "Could not verify" means unchecked, **not** disputed. To finish the check, allow those hosts in the session's network settings or rerun when search is available.

| # | Claim | Verdict | Evidence |
|---|---|---|---|
| 1 | All originally listed repo URLs resolve | confirmed (17/17; none removed) | `git ls-remote` |
| 2 | Repo licences | confirmed; Llamascopium filled in (MIT) | cloned LICENSE / pyproject.toml |
| 3 | Prompting alone moves MEQ 0.046→0.748 | confirmed from authors' CSV (n=3,000); paper itself not opened | https://github.com/teddy4445/can_llm_get_high |
| 4 | Toy noise project: entropy 10.35→9.19, "one prompt" | corrected: four prompts, lower at top dose in all | https://github.com/l0d0v1c/psychedelicLLM |
| 5 | PsyNamic is "LLM/BERT-based" | corrected to BERT-based (README names no LLM) | https://github.com/dcr-unibe-ch/PsyNamic |
| 6 | Dataset licences not checked | filled in: CC0 | https://github.com/OpenNeuroDatasets/ds006072 ; https://github.com/OpenNeuroDatasets/ds003059 |
| 7 | Gap 2: no LLM study with clinical toolkit | corrected: counter-examples exist | https://github.com/cneckar/neuromod-llm-poc ; https://github.com/nhasseilyas2-jpg/LLM-Drug |
| 8 | Gap 3 / report-faithfulness seed is new | corrected: largely done | https://github.com/UKGovernmentBEIS/llm-self-steering ; https://github.com/safety-research/introspection-mechanisms |
| 9 | MDMA advisory vote dated Aug 2024 | corrected to June 2024 (CRL Aug 2024) [BK] | training knowledge only |
| 10 | Compass NDA accepted, priority review, goal 4 July 2027 | could not verify | https://www.businesswire.com/news/home/20261223456848/en/ (unreachable) |
| 11 | EO 14401 and its provisions | could not verify | https://www.federalregister.gov/documents/2026/04/22/2026-07907 (unreachable) |
| 12 | DEA must reschedule after approval; likely product-only | could not verify | https://www.npr.org/2026/12/22/nx-s1-6079926/dea-has-to-reschedule-psychedelics-after-an-fda-decision (unreachable) |
| 13 | FDA final guidance, July 2026 | could not verify | link in §I |
| 14 | COMP005/006 effects | could not verify | links in §A |
| 15 | Helus HLP003 −7.6 / −7.0, n=222 | could not verify | https://ir.helus.com/ (unreachable) |
| 16 | DT120 Voyage / Panorama / Emerge | could not verify | links in §B |
| 17 | MDMA resubmission without new phase 3, Aug 2026 | could not verify | https://www.hcplive.com/view/mdma-assisted-therapy-nda-resubmitted-fda-ptsd (unreachable) |
| 18 | Usona: no public topline; reported NDA | could not verify | https://clinicaltrials.gov/study/NCT06308653 (unreachable) |
| 19 | EPISODE, SPL026, smoking, cocaine, OCD trial results | could not verify | links in §A, §D, §G |
| 20 | Szigeti equal-unblinding meta-analysis ≈0.3 HAM-D | could not verify | links in §L |
| 21 | BPL-003 / Lilly acquisition; GH001 status | could not verify | links in §D |
| 22 | Oregon, Colorado, New Mexico, Australia figures | could not verify | links in §I |
| 23 | Older anchors: phase 2b −6.6; MAPP1/2; alcohol trial; lithium reports; Myran 3.5; Martial 2019 | match training knowledge [BK]; not confirmed online | none this session |

**Possibly missing (from training knowledge only, verify before use):** AbbVie's bretisilocin (short-acting psychedelic acquired from Gilgamesh, 2025) and Reunion's RE104 (postpartum depression) are clinical programmes the report does not mention. No systematic search for missed 2025–2026 work was possible.

**Also note:** the sibling report `12-prior-art-psychedelics-in-llms.md` covers LLM prior art in more depth; its non-GitHub claims were not checked here.
