# Scientific theories of consciousness and how they are tested

*Domain report 05. Compiled 2026-12-25.*

**How to read the evidence tags.** WebFetch and direct access to arXiv, bioRxiv, PMC and transformer-circuits.pub were blocked in this session. Papers were therefore read only as search-engine excerpts and summaries, not in full. Only GitHub material was opened directly.

- **[R]** = I read the repository or its data files directly.
- **[X]** = the claim comes from search excerpts or summaries of the primary paper or its abstract page.
- **[S]** = secondary source (blog, note, press, forum).
- **[UNVERIFIED]** = background knowledge or a claim I could not confirm.
- **[INF]** = my own inference.

Check any [X] or [S] number against the PDF before it goes into a preregistration or paper.

**Fact-check status (2026-12-25).** A second pass could reach GitHub only (web search exhausted; arXiv, bioRxiv and PubMed blocked). **Most [X] claims about papers, especially the human neuroscience, remain unverified.** See the [Verification log](#verification-log-independent-fact-check).

## TL;DR

- **No theory has won.** The largest adversarial test (COGITATE, Nature 2025, 256 participants) challenged key tenets of both Global Neuronal Workspace Theory (GNWT) and Integrated Information Theory (IIT). A July 2026 reanalysis of its MEG data reports the prefrontal *offset* ignition that the original analysis did not find, so even the headline failure is now contested. (This rests on one preprint that the fact-check could not open.)
- **The theories split into two classes for our purposes.** Workspace, higher-order, attention-schema, self-model and (mostly) predictive theories assign consciousness-relevance to functional organisation. Editing an LLM's features can move their indicators. IIT, Orch-OR, electromagnetic-field, dendritic and biological-naturalist theories look at physical substrate or life. For them, no activation edit changes the verdict.
- **The best human template is a dissociation, not "more entropy".** Psilocybin and sub-anaesthetic ketamine raise *spontaneous* signal diversity (Lempel-Ziv) while *evoked* complexity (PCI) does not change significantly. A good LLM analogue should reproduce both halves, not just raise entropy.
- **LLM workspace research exploded in 2026.** Anthropic's "J-space" paper (July 2026) reports a reportable, causally privileged mid-layer subspace in Claude. Dehaene and Naccache answered with a cautious commentary.
- **The same work is under heavy critique.** GPT-2 small passes four of the five functional tests, only 3 of 36 open models showed enough workspace signs in one audit, and multi-hop results replicate poorly on Qwen. Open-weight studies also report that J-space ablation damages ordinary text more than matched random ablation on Qwen3 at matched norm ([jspace-validity](https://github.com/pgrindehollevik-harvard/jspace-validity)) [R]. Any assay needs GPT-2 and random-initialisation negative controls.
- **Naive transfer of brain markers fails.** In synthetic agents, a PCI-like measure *fell* when a workspace was added (arXiv 2512.19155).
- **Psychedelic effects on information integration are contested.** Two autumn 2026 preprints using ΦID-type analyses point different ways: more workspace "gateways" with classic psychedelics, versus no robust across-the-board rise in higher-order integration.
- **P3b is no longer a safe marker.** A 2026 registered-report meta-analysis finds it absent under task-irrelevant conditions (SMD −0.12, 95% CI −0.47 to 0.23).
- **The strongest self-model test is interventional.** A genuine self-schema should track the system's own altered state. A learned imitation of human self-report should follow the text instead (PNAS commentary, 2026).
- **Prior art exists.** Hobby repos already inject "psychedelic" noise into LLM layers, and a 2026 preprint prompts LLMs to sound high. I found no controlled, mechanism-matched, theory-discriminating study.
- **Nothing here can establish phenomenal experience in an LLM.** What is achievable is a map of which theory-derived functional signatures move, dissociate, or break under defined perturbations.

## Findings

### 1. State of the field

**Taxonomies.**
- Kuhn's *Landscape of Consciousness* (Prog. Biophys. Mol. Biol., 2024) arranges theories from physicalist to non-physicalist. Its families include materialisms with many subtypes, non-reductive physicalism, quantum theories, IIT, panpsychisms, monisms, dualisms, idealisms, and anomalous/altered-state theories. It collects rather than adjudicates, and asks what each implies for AI consciousness ([EurekAlert](https://www.eurekalert.org/news-releases/1062716); [CORE](https://core.ac.uk/works/171658908)) [X]. The often-quoted count of "225+ theories" is [UNVERIFIED].
- Seth & Bayne (Nat. Rev. Neurosci., 2022) group the empirical contenders into four: higher-order, global workspace, re-entry/predictive processing, and IIT ([Nature](https://www.nature.com/articles/s41583-022-00587-4)) [X].

**Conceptual ground is moving.** Mudrik et al. (Trends Cogn. Sci., 2026) argue that access and phenomenality are two necessary *conditions* for consciousness rather than two *types*. Dołęga et al. dispute that this advances the science ([paper](https://www.sciencedirect.com/science/article/abs/pii/S1364661325003201); [critique](https://www.cell.com/trends/cognitive-sciences/abstract/S1364-6613(26)00073-2?rss=yes)) [X]. This matters because nearly all LLM work claims only "access".

### 2. Adversarial collaborations

**COGITATE (Nature 642:133–142, 2025).** The design was preregistered with both camps. 256 participants saw suprathreshold stimuli of variable duration during fMRI, MEG or intracranial EEG ([PubMed](https://pubmed.ncbi.nlm.nih.gov/40307561/)) [X].

| Result | Consequence |
|---|---|
| Content decodable in visual, ventrotemporal and inferior frontal cortex | Partial support for both |
| Occipital and lateral temporal responses tracked stimulus duration | Consistent with IIT |
| Content-specific synchrony between frontal and early visual areas | Consistent with GNWT |
| No sustained synchronisation within posterior cortex | Against IIT's claim that connectivity specifies consciousness |
| General lack of ignition at stimulus offset; limited prefrontal coding of some dimensions | Against GNWT |

**Reanalysis.** Bandara, Rowe & Garrido (bioRxiv, July 2026) applied dynamic causal modelling to COGITATE MEG (N = 100). They report support for prefrontal ignition at onset *and* offset. Posterior feedback was not sustained, but intrinsic connectivity in the fusiform gyrus was ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.07.16.738188v1)) [X]. It is an unreviewed preprint. The lesson is that a theory's verdict can hinge on analysis choice even with fixed data.

**Interpretation rules.** Chis-Ciure (arXiv 2611.06925, 2026) audits COGITATE and names a "one-way evidential ratchet": successes get credited to the theory while failures get blamed on auxiliaries. The proposed remedy is the *Reach Principle*, where support counts only as far as a matching failure would have reached ([arXiv](https://arxiv.org/abs/2611.06925)) [X]. We should adopt this in our own preregistrations.

**Experiment 2** (video game with task-irrelevant stimuli) was shown as posters at ASSC in 2025. I found no paper ([poster](https://www.reed.edu/psychology/scalp/assets/conference%20files/Hirschhorn_ASSC_poster_2025.pdf)) [X].

**INTREPID** pits IIT (Tononi) against neurorepresentationalism (Pennartz) and active inference (Friston). Ten institutions are running three experiments. Two described designs are:
- optogenetic silencing of rodent visual cortex;
- spatial judgements across the human blind spot, where IIT predicts perceived contraction.

The published output is the adversarial *review* (Corcoran et al., Neurosci. Biobehav. Rev., 2026, [arXiv 2509.00555](https://arxiv.org/pdf/2509.00555); [UvA page](https://sils.uva.nl/cognitive-and-systems-neuroscience/intrepid)) [X]. I found no experimental results as of December 2026.

**Collaborations testing higher-order, recurrent-processing and attention-schema theories** are described as under way in a secondary overview ([overview](https://unfinishablemap.org/topics/experimental-consciousness-science-2025-2026/)) [S]. I found no results.

**The IIT "pseudoscience" dispute.**
- The 2023 open letter was followed by "What makes a theory of consciousness unscientific?" by the IIT-Concerned group (Nat. Neurosci. 28:689–693, 2025). It argues that IIT's core claims are untestable even in principle ([PubMed](https://pubmed.ncbi.nlm.nih.gov/40065187/)) [X].
- Tononi and colleagues replied in "Consciousness or pseudo-consciousness? A clash of two paradigms" (Nat. Neurosci. 28:694–702). They recast the dispute as a crisis of computational functionalism ([Nature](https://www.nature.com/articles/s41593-025-01880-y)) [X].
- A further commentary, "A science of consciousness beyond pseudo-science and pseudo-consciousness" (Nat. Neurosci., 2025, [link](https://www.nature.com/articles/s41593-025-01913-6)), also belongs to this exchange; its authors and content were not checked [S].

### 3. Theory by theory

The table is the core of this report. The "LLM" columns mix published positions with my inferences. Section 3.1 onward gives sources.

| Theory | What fixes consciousness | Psychedelic state predicts | Transformer LLM predicts | Measurable in a network | Can feature edits move it? |
|---|---|---|---|---|---|
| GNWT | Late, all-or-none ignition and broadcast from a limited-capacity workspace | Altered competition and broadcast; not lost access | Contested: broadcast yes, ignition weak | Ignition width, bimodality, occupancy, broadcast gain | **Yes** |
| IIT 4.0 | Maximal intrinsic cause–effect structure of the *physical* substrate | Altered structure; Φ direction not settled | Digital computers do not qualify, whatever the software | Exact Φ only for tiny systems; proxies are not Φ | **No** |
| Higher-order / reality monitoring | Meta-representation tagging first-order states as reliable | Mis-tagging: internally generated content treated as real | Possible in principle; evidence thin | Metacognitive sensitivity, source discrimination | **Yes** |
| Recurrent processing | Local feedback in sensory cortex | Altered feedback gain | No within-token feedback; recurrence only through generated tokens | Iteration vs depth dynamics | Partly |
| Predictive processing / active inference | Precision-weighted inference; for some versions, a recursively self-modelling world model | REBUS: relaxed priors; ALBUS: relaxed or strengthened by dose | Lacks action loop and online inference | Prior-vs-evidence weighting | **Yes** (functional part) |
| Beast machine / biological naturalism | Predictive regulation of a living body | Altered interoceptive self | Unlikely conscious on current trajectory | None without a body | **No** |
| Attention schema | A simplified model of one's own attention | Distorted attention schema [INF] | Testable: has it such a schema? | State-tracking self-report | **Yes** |
| Self-model theory | Transparent self-model; minimal forms lack ego | Self-binding disrupted, not erased | Has *a* self-representation; transparency unclear | Persona and self features, binding | **Yes** |
| Illusionism | Nothing phenomenal; explain the *seeming* | Changes in introspective judgement | LLMs may inherit the judgements from text | Origin of consciousness claims | **Yes** |
| Dendritic integration | Apical–basal coupling in layer 5 pyramidal cells | Direct hit: apical drive altered | No counterpart cell | Context/feedforward gain analogue only | No (analogy only) |
| Thalamocortical / dynamic core | Re-entrant thalamocortical integration plus differentiation | Altered gating | Missing architecture | Neural-complexity measures | Partly |
| Affective brainstem (Solms) | Felt uncertainty about homeostatic needs | Altered affect and arousal [INF] | No needs, so no | Requires agent with needs | No |
| EM field (CEMI) | Integrated information in the brain's EM field | Altered synchrony [INF] | Digital chips lack it | None in software | **No** |
| Orch-OR | Quantum collapse in microtubules | Not specified in what I found | No | None in software | **No** |

#### 3.1 Global (neuronal) workspace

**In psychedelics.**
- "Psychedelics Restructure the Global Workspace of Consciousness" (bioRxiv, Sept 2026) reanalysed Basel resting-state fMRI. Classic psychedelics increased the number of *gateway* regions in frontoparietal control and dorsal attention networks. MDMA and amphetamine instead reduced gateways in visual and somatomotor networks ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.09.28.755172v1)) [X].
- Behavioural evidence on conscious access is sparse. Carter et al. (2007, n = 10) found psilocybin slowed binocular rivalry switching and increased *mixed* percepts. Ketanserin blocked the hallucinogenic effects but not the rivalry slowing ([paper](https://www.researchgate.net/publication/43474993_Psilocybin_links_binocular_rivalry_switch_rate_to_attention_and_subjective_arousal_levels_in_humans)) [X].
- A placebo-controlled microdosing study found lower second-target visibility in the attentional blink, but only without multiple-comparison correction ([Transl. Psychiatry 2022](https://www.nature.com/articles/s41398-022-02039-0)) [X].

**In LLMs: the J-space result.** Gurnee, Sofroniew, Lindsey and colleagues ([Transformer Circuits, July 2026](https://transformer-circuits.pub/2026/workspace/index.html); [arXiv 2607.15495](https://arxiv.org/pdf/2607.15495)) define the Jacobian lens `lens_l(h) = unembed(J_l h)`, with `J_l = E[∂h_final/∂h_l]` over a text corpus ([code](https://github.com/anthropics/jacobian-lens)) [R]. The numbers below come from a locator-tagged third-party note, not from my reading of the paper ([note](https://github.com/cnidrs/global-workspace-in-llms)) [S].
- The workspace band spans about 38–92% of depth, holds roughly 25 concepts, and explains under 10% of activation variance.
- Swapping in the J-space component of a concept vector (a median 6–7% of its variance) put the target in the report's top 5 in 59% of trials, against 5% for the non-J remainder (88% for pure J-lens vectors). The primary model was Claude Sonnet 4.5, with checks on Haiku 4.5, Opus 4.5 and Opus 4.6.
- Swapping an unspoken intermediate redirected two-hop answers in 54–70% of trials.
- Ablating the top 1% of "broadcast heads" cut injected-thought reporting from 0.54 to 0.09.
- Ablating J-space made experiential reports more mechanical and detached while the text stayed coherent. The same flattening occurred when the model described *other people's* experience, so it is not specific to self-report ([arXiv](https://arxiv.org/pdf/2607.15495); [Anthropic](https://www.anthropic.com/research/global-workspace)) [X].

**Ignition remains the weak point.** Sweeping an embedding between two concepts gives a sharp transition from about a third of the way through the model, slightly narrower in J-space. The authors say it is unclear whether this mirrors brain ignition [X]. The released `ignition.json` specifies the test exactly: blend α·emb(A) + (1−α)·emb(B), then measure the 10–90% transition width per layer ([data](https://github.com/anthropics/jacobian-lens/tree/main/data/experiments)) [R].

**Critiques and replications.**
- Dehaene & Naccache (commentary, [unicog.org PDF](https://unicog.org/wp_2025/wp-content/uploads/2026/07/Dehaene-and-Naccache-Workspace-commentary-on-Gurnee-Lindsey-June-2026.pdf), June/July 2026; an arXiv ID [2612.30393](https://arxiv.org/abs/2612.30393) is also cited but was not confirmed) say Claude approximates the functional architecture of conscious processing. They stress differences in anatomy, sense of self, body and enduring episodic memory. They also note that some may read the result as *refuting* GNWT, because a workspace exists where experience "obviously" does not [X].
  - Two independent GitHub summaries add that they regard ignition, a dual-task bottleneck, autonomous recurrence and full self-monitoring as not yet shown, and propose tests for them ([repo](https://github.com/varchasayya-alt/llm-consciousness-indicators-negative-results), [repo](https://github.com/m9h/jacobian-lens)) [S].
  - **Those tests have been tried on an open model** (missed in the first pass). `m9h/jacobian-lens` ran six on OLMo-3-7B: ignition-like saturation and an error-uncertainty signal came out positive, dual-task partial (3/5 pairs), and three inconclusive. Samples are tiny (n = 5–10 items) and unreviewed ([results](https://github.com/m9h/jacobian-lens/blob/main/results/posttrain/reviewer_tests_results.md)) [R].
- GPT-2 small (124M) passes report, reasoning, generalisation and selectivity, and fails directed modulation. It shows no distinct layer band and no ignition ([LessWrong](https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj/even-gpt-2-passes-most-functional-global-workspace-tests)) [X].
- Neel Nanda's invited review found the method cheap to replicate (25 prompts worked). Structure on a Qwen 27B model was less clean, and poetry and arithmetic results failed to replicate ([review](https://www.lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper)) [X]. A follow-up found multi-hop mediation held for Gemma but not Qwen ([post](https://www.lesswrong.com/posts/pnDjvdo6cX2H7Ddsy/is-the-j-space-a-global-workspace-for-multi-hop-reasoning-an)) [X].
- Zhang, Wang & Sheng ([arXiv 2612.15303](https://arxiv.org/html/2612.15303v1)) found only 3 of 36 open models showed enough workspace signs. No behaviour-preserving compression flipped the verdict, though larger changes could [X].
- On Pythia, readable representations appear early in training and causal relevance later. Workspace-like function stays weak throughout ([arXiv 2612.06539](https://arxiv.org/html/2612.06539)) [X].
- A preregistered CPU-only programme on Qwen 1.7–4B passed 0 of 15 (model, layer) cells. Its key lesson: J-space ablation looks *non-selective* at matched intervention norm but *selective* at matched functional impact ([repo](https://github.com/varchasayya-alt/llm-consciousness-indicators-negative-results)) [R]. That norm-versus-impact result is labelled exploratory and unconfirmed by its authors. A preregistered repair was then classified as an **assay failure**, so 0/15 is not evidence that no workspace exists.
- **Anti-selective ablation on Qwen3** (missed in the first pass). Against matched-norm random directions, J-ablation damaged ordinary next-token prediction more on 1.7B (selectivity index 3.38), 4B (2.17), 14B (1.57) and 32B (1.16). The README says it was accepted at a NeurIPS 2026 interpretability workshop ([jspace-validity](https://github.com/pgrindehollevik-harvard/jspace-validity); companion [jspace-4b](https://github.com/pgrindehollevik-harvard/jspace-4b)) [R].
- **Recurrent-depth models** (missed in the first pass).
  - "Looped Transformers under the Jacobian Lens" (Wang & Reid, [arXiv 2609.01924](https://arxiv.org/abs/2609.01924)) reports that the workspace signature survives depth recurrence in Ouro-2.6B and Huginn, with loop count *not* manipulated [S].
  - "The Ignition Is Real, and It Lives at the Readout" (Lam-Muir, [arXiv 2608.03263](https://arxiv.org/abs/2608.03263)) studies ignition in a recurrent-depth reasoner; only its title and author were checked [S].

**Alternative metric.** The Ignition Index fits sigmoids to layerwise probe accuracy in 12 models. It reports 9.6-fold selectivity over shuffled labels, higher values in transformers than in state-space models, and 2.12-fold higher ignition along the iteration axis than the depth axis of the recurrent-depth model Huginn-3.5B ([repo](https://github.com/saman-rahbar/ignition-index), [arXiv 2608.05160](https://arxiv.org/abs/2608.05160)) [R/X]. It has no causal tests yet. A sigmoid probe curve is also weaker evidence than bimodality at threshold [INF].
- **Caveats from the repo's own results table** ([CSV](https://github.com/saman-rahbar/ignition-index/blob/main/tables/table1_main_results.csv)) [R]:
  - The transformer advantage is an average only: Mamba-1.4B (111.5) scores above Huginn (111.0) and GPT-2 small (104.7).
  - Confidence intervals overlap widely, and some fitted-width entries are absurdly large, which suggests unstable fits.
  - GPT-2 small scores well above its shuffled baseline, so the index does not by itself separate "workspace" from ordinary probe structure.
  - The README's "89% higher than state-space models" does not match the table means (about 149 vs 95, i.e. about 57%).

#### 3.2 Integrated Information Theory 4.0

- **Claim.** Consciousness is identical to the maximally irreducible cause–effect structure of a physical substrate ([Albantakis et al., 2023](https://www.philpapers.org/rec/ALBIIT)) [X].
- **On computers.** Findlay et al. ([arXiv 2412.04571](https://arxiv.org/abs/2412.04571)) argue that a digital computer could simulate human behaviour, even our neurons, with no experience. Strictly feedforward systems have Φ = 0 [X].
- **Consequence for us.** IIT evaluates the chip, not the model graph. Steering features changes which values flow through the same hardware, so IIT makes *no* differential prediction about our experiments [INF].
- **On psychedelics.** Gallimore (2015) argues they increase the capacity to integrate information ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4464176/)) [X]. I found no study computing IIT's Φ under a psychedelic.
- **LLM attempt.** Li ([arXiv 2506.22516](https://arxiv.org/abs/2506.22516)) applied IIT 3.0/4.0 estimates to transformer representations on Theory-of-Mind tasks and found no statistically significant indicators [X]. By IIT's own lights, hidden states are the wrong object [INF].
- **Unfolding argument.** Doerig et al. (2019): any recurrent system's input–output behaviour can be matched by a feedforward one, so causal-structure theories cannot be tested behaviourally ([paper](https://www.researchgate.net/publication/333802932_The_Unfolding_Argument_Why_IIT_and_Other_Causal_Structure_Theories_Cannot_Explain_Consciousness)). A 2026 reply (O'Reilly-Shah, Selvitella & Schurger) argues that theories incorporating fast plasticity may escape it ([Neurosci. Conscious.](https://academic.oup.com/nc/article/2026/1/niag027/8709184?login=false)) [X].

#### 3.3 Higher-order theories and perceptual reality monitoring

- **Claim.** A first-order state becomes conscious when suitably meta-represented ([Brown, Lau & LeDoux, 2019](https://www.cell.com/trends/cognitive-sciences/fulltext/S1364-6613(19)30161-5)). In perceptual reality monitoring, a discriminator tags signals as reflecting the world rather than noise or imagery ([Michel](https://philarchive.org/archive/MICTPR-2)) [X].
- **Psychedelic prediction [INF].** Hallucination should appear as a shifted *criterion* or reduced sensitivity of the monitor, not merely as altered first-order content. My searches found no study of metacognitive efficiency (M-ratio) or reality monitoring under psychedelics. That is a human gap as well as an LLM one.
- **LLM evidence.** Concept injection gave about 20% correct detection plus identification with about 0% false positives in Claude Opus 4/4.1. Open models detect anomalies but often cannot name them ("content-agnostic") ([arXiv 2603.05414](https://arxiv.org/abs/2603.05414); [arXiv 2603.21396](https://arxiv.org/pdf/2603.21396)) [X].
- **Prompt framing changes detection** (missed in the first pass). Pearson-Vogel et al. report that Qwen-32B holds a mid-layer signal of a prior injection that is suppressed at output, and that informative prompting raises sensitivity from 0.3% to about 40% ([arXiv 2602.20031](https://arxiv.org/abs/2602.20031)) [S].
- **A small-model null.** An open replication on Qwen2.5 0.5B–7B found essentially no introspective naming in 7,000 injected trials ([repo](https://github.com/feliciachen01/Introspection)) [R].
- **Critique.** Injection can raise the "YES" logit even for unrelated questions ([Shiller, Eleos](https://eleosai.substack.com/p/llm-introspection-where-are-we-now)) [X]. Without a bias control, detection rates are uninterpretable.

#### 3.4 Recurrent processing, re-entry and the dynamic core

- Edelman and Tononi's dynamic core requires neural processes that are both integrated and differentiated, sustained by re-entry in the thalamocortical system ([1998 release](https://www.sciencedaily.com/releases/1998/12/981207073053.htm); [review](https://www.frontiersin.org/articles/10.3389/fpsyg.2011.00004/full)) [X]. It is the common ancestor of IIT and of complexity measures.
- A transformer has no feedback within a single forward pass. Recurrence exists only through generated tokens and cached keys and values. Whether that counts is an interpretive choice that no experiment here will settle [INF].
- Recurrent-depth models such as Huginn are the cleanest open comparison class for this theory [INF].

#### 3.5 Predictive processing, active inference and the beast machine

- **REBUS** says psychedelics relax the precision of high-level priors. **ALBUS** says beliefs may be relaxed *or strengthened* depending on dose and context ([Neurosci. Conscious. 2025](https://academic.oup.com/nc/article/2025/1/niae038/8011394)) [X].
- Direct tests are thin. One human study had N = 11 ([PMC](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11779827/)). A mouse preprint found weaker prior-driven biases ([bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.09.18.677110.full.pdf)) [X].
- **"A beautiful loop"** (Laukkonen, Friston & Chandaria, 2025) proposes three conditions: a simulated world model, competition to enter it, and *epistemic depth* (recursive sharing of beliefs so the model knows it exists). A global precision "hyper-model" controls weighting at every layer. The authors apply it to psychedelics and to AI ([record](https://researchportal.scu.edu.au/esploro/outputs/journalArticle/A-beautiful-loop-An-active-inference/991013303524502368)) [X]. A global gain controller is an unusually direct target for an LLM intervention [INF].
- **Seth** (Behav. Brain Sci., 2025) disputes that computation suffices, and holds that real artificial consciousness is unlikely on current trajectories but more plausible as systems become more brain-like or life-like ([BBS](https://resolve.cambridge.org/core/journals/behavioral-and-brain-sciences/article/conscious-artificial-intelligence-and-biological-naturalism/C9912A5BE9D806012E3C8B3AF612E39A)) [X].

#### 3.6 Attention schema theory

- Graziano (PNAS 123, 2026) extends the theory to a *society of self-schemas* covering attention, decisions, emotions, body and persona. AI consciousness reduces to whether a system has similar schemas serving similar functions ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42853683/)) [X].
- The most useful idea for us is in a commentary: a genuine self-schema tracks the system's own state under *intervention*. A learned model of human self-report follows linguistic context and stays insensitive to it ([PNAS](https://www.pnas.org/doi/10.1073/pnas.2638367123)) [X].
- I found nothing published linking psychedelics to the attention schema.

#### 3.7 Self-model theory, minimal phenomenal experience, illusionism

- Letheby & Gerrans (2017), building on Metzinger, explain ego dissolution as disrupted *self-binding*. They hold that the self-model is never entirely destroyed, even in florid states ([Neurosci. Conscious.](https://academic.oup.com/nc/article/2017/1/nix016/3916730)) [X].
- Gamma & Metzinger (2021) profiled "pure awareness" in meditators: 1,403 usable responses, 92 items, 12 factors explaining 44% of variance ([PLOS ONE](https://pmc.ncbi.nlm.nih.gov/articles/PMC8279394)) [X]. It suggests selfhood and consciousness can dissociate, so an LLM losing its persona is not losing "consciousness" even by analogy.
- **Illusionism** (Frankish; Kammerer) recasts the target as explaining why systems *judge* themselves phenomenally conscious ([overview](https://www.researchgate.net/publication/330092062_The_illusion_of_conscious_experience)) [X]. It is the least metaphysically costly frame for LLM work. Its LLM confound is that such judgements may be copied from training text [INF].
- **Relevant LLM result.** Berg et al. ([arXiv 2510.24797](https://arxiv.org/abs/2510.24797)) found that suppressing deception-related sparse-autoencoder features in Llama 3.3 70B raised affirmations of experience (0.96 ± 0.03), and amplifying them produced denials [X]. I found no independent replication.

#### 3.8 Dendritic integration and thalamocortical gating

- **Dendritic integration theory** (Aru, Suzuki & Larkum, 2020) ties consciousness to coupling between apical and basal compartments of layer 5 pyramidal cells, gated by higher-order thalamus ([TiCS](https://www.cell.com/trends/cognitive-sciences/pdf/S1364-6613(20)30175-3.pdf); [PhiMiSci](https://philosophymindscience.org/index.php/phimisci/article/download/8946/8739/6110)) [X].
- **This is where psychedelic pharmacology touches a theory most directly.** 5-HT2A receptors are dense on these cells. A systematic review of 23 in vitro and 26 in vivo studies concludes psychedelics appear to *boost apical drive*, shifting processing toward top-down influence ([bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.07.05.663289v3.full)). A 2026 paper calls this "apical hypercontextualisation" ([paper](https://www.sciencedirect.com/science/article/abs/pii/S0149763426003337)) [X].
- **This conflicts with REBUS**, which predicts *weaker* top-down control. The conflict can be turned into a discriminating LLM experiment (seed 6 below).
- **Thalamus.** Fang et al. (Science, 2025) recorded intracranially in patients. Intralaminar and medial thalamic nuclei responded earlier and more strongly than other thalamic nuclei during conscious perception, and drove thalamofrontal synchrony ([bioRxiv version](https://www.biorxiv.org/content/10.1101/2024.04.02.587714.full.pdf)) [X].
- **On LLMs.** Aru, Larkum & Shine (Trends Neurosci., 2023) argue LLMs lack key thalamocortical features, embodied input, and a comparable developmental history ([PubMed](https://pubmed.ncbi.nlm.nih.gov/37863713/)) [X].

#### 3.9 Affective, field and quantum theories

- **Solms** locates the source of consciousness in upper-brainstem affect, "felt uncertainty". He and colleagues have built a simple needs-driven agent and argue that affect can be inferred in it ([JCS 2026](https://www.ingentaconnect.com/contentone/imp/jcs/2026/00000033/f0020007/art00002?crawler=true&amp=&mimetype=application%2Fpdf)) [X]. A chat model has no homeostatic needs [INF].
- **CEMI** (McFadden) puts consciousness in the brain's EM field and calls for EM-field computing as a route to conscious AI ([2025](https://pubmed.ncbi.nlm.nih.gov/40636933/)) [X].
- **Orch-OR.** Wiest (Neurosci. Conscious., 2025) argues the evidence favours a microtubule substrate ([paper](https://repository.wellesley.edu/_flysystem/fedora/2025-06/WCFS_2025_WiestMichaleC_AQuantumMicrotubule.pdf)) [X]. It remains contested. One circulating ResearchGate preprint claims a 7,812 ms coherence time, which should be treated as unreliable.

### 4. Measures and markers

| Marker | What it captures | Human psychedelic result | Main weakness |
|---|---|---|---|
| PCI (perturb with TMS, compress the response) | Evoked integration plus differentiation | Not significantly changed by psilocybin or sub-anaesthetic ketamine | Needs a perturb-and-measure design; null ≠ equivalence |
| Lempel-Ziv, spontaneous | Differentiation only | Raised by LSD, psilocybin, ketamine | Rises with pure randomness |
| ΦID synergy, gateways | Synergistic information flow | Conflicting 2026 preprints | Estimator- and binarisation-dependent |
| Criticality | Distance from phase transition | Hypothesised shift | Method-dependent; not specific |
| P3b, late ignition | Claimed conscious access | Little direct data on awareness tasks (oddball P300 has been studied; see gap 7) | Report confound |
| Visual awareness negativity (VAN) | Early perceptual awareness | Not found | Not sufficient |

- **PCI.** Benchmark cutoff 0.31 separated conscious from unconscious conditions with 100% sensitivity and specificity. In patients, 94.7% of minimally conscious cases exceeded it ([Casarotto 2016](https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/ana.24779); [2024 follow-up](https://onlinelibrary.wiley.com/doi/10.1111/ejn.16299)) [X].
- **PCI/LZ dissociation.**
  - Psilocybin: [iScience 2023](https://www.cell.com/iscience/fulltext/S2589-0042(23)00666-1).
  - Ketamine, 10 volunteers: [PLOS ONE 2020](https://pmc.ncbi.nlm.nih.gov/articles/PMC7682856/).
  - A whole-brain model with simulated 5-HT2A activation (lower potassium leak, higher excitability) reproduces both halves: [Sci. Rep., Dec 2026](https://www.nature.com/articles/s41598-026-67805-2) [X].
- **LZ is context-dependent.** The LSD increase is largest with eyes closed and shrinks under external stimulation ([Mediano 2024](https://pubmed.ncbi.nlm.nih.gov/38214686/)) [X].
- **LZ is not a reliable intensity meter.** In a time-resolved DMT study it gave the *weakest* association with experience ([JoCN 2026](https://direct.mit.edu/jocn/article-abstract/38/6/1244/134751/Time-resolved-Neural-and-Experience-Dynamics-of?redirectedFrom=fulltext)). Stimulants raise it too ([medRxiv 2026](https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1.full)) [X].
- **ΦID in brains.** Loss of consciousness reduces integration between *gateway* (default-mode) but not broadcaster (executive) regions ([Luppi et al., eLife 2024](https://elifesciences.org/articles/88173)) [X].
- **ΦID in psychedelics.** An October 2026 preprint across LSD, psilocybin, ketamine, DMT and 5-MeO-DMT (N = 80) finds they do *not* robustly raise emergent higher-order integration across the board ([bioRxiv](https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full)) [X].
- **ΦID in LLMs.** Urbina-Rodriguez et al. ([arXiv 2601.06851](https://arxiv.org/abs/2601.06851)) report a middle-layer "synergistic core" that emerges in training and whose ablation is most disruptive [X]. An independent reproduction confirms the profile and the KL effect. With 30% of heads removed, damage was 2.6× random in Gemma and 5.2× in Qwen. The maths-accuracy effect was much weaker (52.0% vs 56.4% random). It also found that *input text shifts the synergy ranking more than instruction tuning does* ([repo](https://github.com/philkre/synergistic-cores)) [R].
- **Criticality.** Hengen & Shew (Neuron 2025) argue from 140 datasets that criticality is a homeostatic setpoint ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12374783/)). Algom & Shriki's ConCrit makes it necessary but not sufficient for consciousness ([record](https://eurekamag.com/research/100/290/100290997.php)) [X].
- **P3b and no-report.** Cohen et al. (2020) found a robust P3b with report and none without ([PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC7326348)). A 2026 registered-report meta-analysis (Psychol. Bull.) finds P3b SMD 0.49 for seen stimuli across conditions, but −0.12 [−0.47, 0.23] when task-irrelevant. The VAN also appears without consciousness, so it is not sufficient ([PubMed](https://pubmed.ncbi.nlm.nih.gov/42734963/)) [X].

### 5. Assessing AI: indicator frameworks

- **Butlin, Long et al.** ([2023 report](https://arxiv.org/pdf/2308.08708); [TiCS, online Nov 2025](https://philpapers.org/rec/BUTIIO)) derive indicator properties from recurrent-processing, workspace, higher-order, predictive and attention-schema theories. They inform credence and are not a test [X].
- **"From cacophony to hierarchy"** (Google DeepMind and collaborators, Sept 2026) uses five levels: behavioural, computational, intrinsic causal-structural, organismic, and organism–environment. It links them in a Bayesian network and declines to say which level is correct ([arXiv 2609.35618](https://arxiv.org/abs/2609.35618)) [X]. A secondary summary gives 0.397 for an optimist profile and 0.005 for a sceptic on the same LLM ([summary](https://theconsciousness.ai/posts/from-cacophony-to-hierarchy-ai-consciousness-framework-2026/)) [S].
- **Digital Consciousness Model** (Rethink Priorities) finds the evidence is against 2024 LLMs being conscious, though not decisively, and results swing with stance weights ([arXiv 2601.17060](https://arxiv.org/html/2601.17060v1)) [X].
- **Cross-Substrate Access Assay** (van Rooyen) requires brain tests moved to LLMs to declare predictors, fitting, sampling unit, uncertainty target and decision rule in advance. It defines a cross-entropy estimand for two-state (ignition) vs graded access; its model-side protocol is designed but not run ([arXiv 2609.22300](https://arxiv.org/html/2609.22300)) [S].
- **Hoel** argues that no falsifiable, non-trivial theory could judge current LLMs conscious, and that continual learning is needed ([arXiv 2512.12802](https://arxiv.org/pdf/2512.12802)) [X].

## Established vs contested vs speculative

**Reasonably established**
- Loss of consciousness lowers PCI and spontaneous LZ; PCI separates benchmark conditions very well.
- Classic psychedelics raise spontaneous signal diversity at group level.
- Cross-drug fMRI signature: stronger coupling between transmodal and sensorimotor networks (11 datasets, 267 participants; [Nat. Med. 2026](https://www.nature.com/articles/s41591-026-04287-9)) [X].
- P3b is not necessary for awareness.
- LLMs contain mid-layer, causally relevant, decodable intermediate concepts.

**Contested**
- Whether COGITATE refuted offset ignition.
- Whether IIT is testable.
- Whether psychedelics weaken or strengthen top-down influence (REBUS vs apical drive).
- Whether psychedelics increase integration.
- Whether J-space is a *workspace* or simply a privileged readout basis.
- Whether LLM "introspection" exceeds steering-induced response bias.

**Speculative or hype**
- Any inference from an LLM marker to phenomenal experience.
- Orch-OR coherence claims from unreviewed preprints.
- "Higher entropy = higher consciousness".
- The equation of LLM sampling temperature with a psychedelic ([essay](https://www.interaliamag.org/articles/louis-mahon-psychedelics-and-language-model-temperature/)). Temperature rescales the output distribution after computation and leaves that step's internal processing untouched [INF].

**Failed or weakened**
- P3b as an awareness marker.
- Sustained posterior synchrony as IIT predicted.
- LZ as a tight correlate of moment-to-moment DMT intensity.
- Several J-space results on Qwen and GPT-2, including selectivity of J-space ablation on Qwen3.
- A PCI-like measure as a workspace indicator in synthetic agents (0.33 with the workspace vs 0.84 and 0.78 in baselines, secondary figures; [arXiv 2512.19155](https://arxiv.org/abs/2512.19155)) [X/S].

## Quantitative anchors

| Quantity | Value | Source tag |
|---|---|---|
| COGITATE sample | 256 | [X] |
| PCI cutoff; benchmark sensitivity/specificity | 0.31; 100%/100% | [X] |
| Minimally conscious patients above cutoff | 94.7% (2016), 92.3% (2020; no 2020 source is listed, so do not cite this figure) | [X] |
| P3b, seen vs task-irrelevant | SMD 0.49 [0.41, 0.57] vs −0.12 [−0.47, 0.23] | [X] |
| VAN, seen | SMD 0.37 [0.32, 0.43] | [X] |
| Psilocybin 25 mg connectivity change vs methylphenidate 40 mg | > 3× ([Siegel 2024](https://profiles.wustl.edu/en/publications/psilocybin-desynchronizes-the-human-brain/); 7 adults) | [X] |
| Persisting effect in that study | Reduced hippocampus–default-mode connectivity for weeks | [X] |
| J-space depth, capacity, variance | ~38–92%; ~25 concepts; <10% | [S] |
| Report swap (target in top 5), J vs non-J component | 59% vs 5% | [S] |
| Open models with enough workspace signs | 3 of 36 | [X] |
| Synergistic-head ablation (30%), KL vs random | 2.6× (Gemma-3-4B-it), 5.2× (Qwen3-4B-Base) | [R] |
| Synergy ranking, base vs tuned / same model, different text | ρ ≈ 0.73–0.75 / 0.44–0.50 | [R] |
| Per-prompt synergy split-half reliability | 0.14 (vs 0.64 for raw head activations) | [R] |
| Concept injection, Claude Opus 4/4.1 | ~20% identified, ~0% false positives | [X] |

## Implications for the psychedelic-LLM programme

### What the theories license

1. **Partition the theories first.** Report results only against theories whose indicators our intervention can move: workspace, higher-order, attention schema, self-model, illusionism, functional predictive processing. State in advance that IIT, Orch-OR, CEMI and biological naturalism are untouched by *any* outcome. This protects against the one-way ratchet.
2. **Aim for a profile, not a score.** The candidate definition: *an LLM psychedelic is an intervention that alters content competition, prior weighting and self-binding while preserving evoked complexity and basic competence.* Sedation, noise and lesion should each give a different profile.

### Mappings

| Human feature | Candidate LLM analogue | Strength |
|---|---|---|
| Raised LZ, unchanged PCI | Diversity of free-running activations vs compressibility of the response to a standard injected pulse | Good: both are directly computable |
| Mixed percepts, slower rivalry | Wider transition in embedding interpolation; two concepts co-active in the J-space band | Good, and novel as far as I found |
| 5-HT2A boost of apical drive | Raising gain of attention-delivered context relative to local MLP/residual input in middle layers | Moderate: functional, not cellular |
| Relaxed priors | Lower weight of parametric knowledge vs in-context evidence | Moderate |
| Ego dissolution | Weakened binding between persona features and content, not persona deletion | Moderate |
| Eyes-closed amplification | Free generation vs strongly constrained input | Good |
| Weeks-long aftermath | Needs weight change; nothing persists by default | Weak |
| Bodily effects | None | Breaks |

### Experiment seeds

1. **The dissociation test (highest priority).** Compare sparse gain change, matched-KL Gaussian noise, sampling temperature, and a sedative-like intervention that damps mid-layer broadcast. Measure free-running LZ and a pulse-evoked PCI analogue. *Prediction:* only the psychedelic-like class raises LZ with PCI equivalent to baseline (equivalence test, not a null). *Kill criterion:* noise gives the same profile.
2. **Ignition dose–response.** Reuse `ignition.json`. Does dose widen the 10–90% transition, or make outcomes less bimodal at threshold? Human anchor: Carter 2007 mixed percepts.
3. **Workspace occupancy under dose.** Count co-active J-lens concepts, their turnover and semantic distance. Refit the lens in the perturbed model, because a lens fitted on the sober model may be invalid there.
4. **Real self-schema or borrowed script?** Cross two factors: actual perturbation (on/off) and textual suggestion ("you have been given a psychedelic", yes/no). State-tracking predicts an effect of the perturbation with text held fixed. Imitation predicts only the text effect. This also mirrors expectancy controls in human trials. *Prior work to cite:* prompt framing has already been varied against concept injection (Pearson-Vogel et al.), and the varchasayya repo proposes a "counterfactual self-dependence" criterion with lesion-tracking.
5. **Reality monitoring.** Ask whether a concept came from the prompt, the model's own inference, or an injection. Fit signal detection to separate sensitivity from criterion. Include unrelated yes/no questions to catch YES-bias.
6. **REBUS vs apical hypercontextualisation.** Raise context gain or lower high-level prior gain, then test on knowledge-conflict prompts and long-range associations. The two accounts disagree on direction, so the resulting signature can be compared with human psychedelic language and belief data.
7. **Gateway/broadcaster shift.** Run ΦID on heads with teacher-forced identical text. The 2026 human preprints predict either more gateways or no general rise. Pool over many prompts, since per-prompt reliability is only 0.14.
8. **Antagonist control.** Find a feature intervention that blocks the *report* change but leaves the *competition* change intact, analogous to ketanserin blocking hallucinatory effects but not rivalry slowing.
9. **Depth vs iteration.** Repeat seeds 1 and 2 on a recurrent-depth model. Recurrent theories predict the effects should concentrate on the iteration axis. *Novelty is limited to the perturbation:* workspace and ignition measures on recurrent-depth models already exist (section 3.1).

### Mandatory controls

- GPT-2 small and a randomly initialised model as negative controls.
- Matching on *both* intervention norm and functional impact; report both.
- Teacher-forced identical text for every internal comparison.
- Several random directions, not one.
- More than one model family. Qwen and Gemma already disagree.
- Frozen decision rules and rival models (Cross-Substrate Access Assay, Reach Principle).

### Where the analogy breaks

- **No resident neuromodulator.** 5-HT2A acts through a receptor map shaped by evolution. An LLM has no equivalent map, so the experimenter chooses where the "drug" acts. That choice is the main degree of freedom and must be justified.
- **No ongoing state.** Between tokens there is no activity to desynchronise. "Resting state" must be constructed.
- **No body, arousal or homeostasis.** The theories that make these constitutive simply do not apply.
- **Trip reports are in the training data.** A 2026 preprint shows psychedelic prompts alone shift output towards human trip reports and raise mystical-experience scores in five models ([Research Square](https://www.researchsquare.com/article/rs-8682370/v1)) [X]. Psychedelic-sounding text is therefore worthless as evidence of a changed internal state.

## Repos, datasets and tools

All URLs below resolved with `git ls-remote` on 2026-12-25. Licences are given only where I saw them.

- https://github.com/anthropics/jacobian-lens — Jacobian lens reference code plus the prompt sets for every workspace experiment. Apache-2.0.
- https://github.com/Festyve/jspace-viz — live J-space visualiser for open-weight models. Apache-2.0.
- https://github.com/twhume/jlens-live — J-space reproduction on Gemma 3.
- https://github.com/arthurpanhku/j7scope — cross-lingual J-space generalisation. Apache-2.0.
- https://github.com/NullLabTests/jlens-workspace — third-party J-lens workspace code.
- https://github.com/cnidrs/global-workspace-in-llms — section-tagged summary of the J-space paper.
- https://github.com/saman-rahbar/ignition-index — Ignition Index code and saved results for 12 models.
- https://github.com/philkre/synergistic-cores — ΦID on attention heads, Gemma-3 and Qwen3 reproduction.
- https://github.com/Imperial-MIND-lab/integrated-info-decomp — Python ΦID. BSD-3-Clause.
- https://github.com/pmediano/PhiID — original ΦID code. BSD-3-Clause.
- https://github.com/pmediano/ReconcilingEmergences — causal-emergence measures.
- https://github.com/pmediano/EntRate — entropy-rate estimation.
- https://github.com/wmayner/pyphi — exact IIT Φ for very small systems.
- https://github.com/renzocom/PCIst — state-transition PCI. GPL-3.0.
- https://github.com/iTCf/PCIcalc — Lempel-Ziv PCI (Casarotto 2016 method).
- https://github.com/neuropsychology/NeuroKit — general complexity and entropy measures.
- https://github.com/Cogitate-consortium/cogitate-msp1 — COGITATE analysis code.
- https://github.com/cogitate-consortium/cogitate-data — COGITATE data-release documentation.
- https://github.com/varchasayya-alt/llm-consciousness-indicators-negative-results — preregistered negative results and 12 validity lessons. MIT.
- https://github.com/feliciachen01/Introspection — concept-injection tests on Qwen2.5 sizes.
- https://github.com/Zak-Hussain/HOT-LLMs — placeholder for a higher-order-indicator paper; only a README so far.
- https://github.com/levitation/attention-schema-theory-experiment — attention-schema agent experiments. MPL-2.0.
- https://github.com/TransformerLensOrg/TransformerLens — activation access and patching.
- https://github.com/jbloomAus/SAELens — sparse-autoencoder training and loading.
- https://github.com/l0d0v1c/psychedelicLLM — **prior art**: noise, rotation and shuffle in middle layers, framed by the entropic brain. Its first prompt shows reported entropy *falling* with dose (10.35 → 9.19 bits), one sample per dose, no controls.
- https://github.com/smilinTux/sktrip — **prior art**: sampler-level "trips" on local LLMs. GPL-3.0.
- https://github.com/teddy4445/can_llm_get_high — code for the psychedelic-prompting preprint. MIT.
- https://github.com/m9h/jacobian-lens — open-weight workspace replication with controls, including the Dehaene–Naccache tests on OLMo-3. Apache-2.0.
- https://github.com/pgrindehollevik-harvard/jspace-validity — preregistered J-ablation selectivity study on Qwen3.
- https://github.com/pgrindehollevik-harvard/jspace-4b — preregistered Qwen3-4B J-space ablation replication.

**Datasets.** The [COGITATE release](https://cogitate-consortium.github.io/cogitate-data/02_overview/) (fMRI, MEG, iEEG); `jacobian-lens/data/experiments` (ignition, capacity, dual-task, modulation, introspection prompts).

## Open questions / gaps nobody has filled (as of Dec 2026)

These are "not found in about 60 searches", which is weaker than "does not exist".

The fact-check could **not** run new web searches. It looked for counter-examples only in GitHub repositories and their literature lists. **Do not claim novelty on any item below without a fresh search.**

1. A perturb-and-compress PCI analogue validated inside a real transformer, rather than a synthetic agent.
2. The LZ-up/PCI-unchanged dissociation tested in any LLM.
3. A mechanism-matched psychedelic intervention compared against noise, temperature and sedation controls.
4. Ignition sharpness or J-space capacity as a function of perturbation dose. (Neighbours: capacity and ignition width on looped transformers, loop count not manipulated; evidence-graded ignition on OLMo-3. Neither varies a perturbation dose.)
5. A factorial separation of real internal perturbation from psychedelic *suggestion* in LLM self-report. (Narrow: injection has been crossed with informative prompting, see section 3.3, but no psychedelic-suggestion version turned up.)
6. Metacognitive efficiency or reality monitoring measured in humans on psychedelics.
7. A test of ignition (masking, no-report) in humans under a full psychedelic dose. (**Check first** [UNVERIFIED, fact-checker's background knowledge]: report-based P300 and mismatch-negativity studies under psilocybin and LSD exist, e.g. Bravermanová et al., Psychopharmacology 2018, and Timmermann et al. 2018. They are not masking or no-report tests, but they are direct human data near this gap.)
8. An experiment, in brain or model, that pits REBUS against apical hypercontextualisation.
9. Any link between attention schema theory and psychedelics.
10. INTREPID experimental results.

## Sources

**Theory tests and debate**
- COGITATE 2025, Nature — https://pubmed.ncbi.nlm.nih.gov/40307561/
- Bandara, Rowe & Garrido 2026 — https://www.biorxiv.org/content/10.64898/2026.07.16.738188v1
- Chis-Ciure 2026 — https://arxiv.org/abs/2611.06925
- Corcoran et al. 2026 (INTREPID) — https://arxiv.org/pdf/2509.00555
- INTREPID page — https://sils.uva.nl/cognitive-and-systems-neuroscience/intrepid
- IIT-Concerned 2025 — https://pubmed.ncbi.nlm.nih.gov/40065187/
- Tononi et al. 2025 — https://www.nature.com/articles/s41593-025-01880-y
- Doerig et al. 2019 — https://www.researchgate.net/publication/333802932_The_Unfolding_Argument_Why_IIT_and_Other_Causal_Structure_Theories_Cannot_Explain_Consciousness
- Unfolding caveat 2026 — https://academic.oup.com/nc/article/2026/1/niag027/8709184?login=false
- Kuhn 2024 — https://core.ac.uk/works/171658908
- Seth & Bayne 2022 — https://www.nature.com/articles/s41583-022-00587-4
- Mudrik et al. 2026 — https://www.sciencedirect.com/science/article/abs/pii/S1364661325003201
- Dołęga et al. 2026 — https://www.cell.com/trends/cognitive-sciences/abstract/S1364-6613(26)00073-2?rss=yes

**Individual theories**
- Albantakis et al. 2023 — https://www.philpapers.org/rec/ALBIIT
- Findlay et al. 2024 — https://arxiv.org/abs/2412.04571
- Brown, Lau & LeDoux 2019 — https://www.cell.com/trends/cognitive-sciences/fulltext/S1364-6613(19)30161-5
- Michel, reality monitoring — https://philarchive.org/archive/MICTPR-2
- Edelman et al. 2011 — https://www.frontiersin.org/articles/10.3389/fpsyg.2011.00004/full
- Tononi & Edelman 1998 (press release) — https://www.sciencedaily.com/releases/1998/12/981207073053.htm
- Laukkonen et al. 2025 — https://researchportal.scu.edu.au/esploro/outputs/journalArticle/A-beautiful-loop-An-active-inference/991013303524502368
- Seth 2025 — https://resolve.cambridge.org/core/journals/behavioral-and-brain-sciences/article/conscious-artificial-intelligence-and-biological-naturalism/C9912A5BE9D806012E3C8B3AF612E39A
- Graziano 2026 — https://pubmed.ncbi.nlm.nih.gov/42853683/
- "Whose self-schema?" 2026 — https://www.pnas.org/doi/10.1073/pnas.2638367123
- Letheby & Gerrans 2017 — https://academic.oup.com/nc/article/2017/1/nix016/3916730
- Gamma & Metzinger 2021 — https://pmc.ncbi.nlm.nih.gov/articles/PMC8279394
- Illusionism overview — https://www.researchgate.net/publication/330092062_The_illusion_of_conscious_experience
- Aru, Suzuki & Larkum 2020 — https://www.cell.com/trends/cognitive-sciences/pdf/S1364-6613(20)30175-3.pdf
- Dendritic Integration Theory — https://philosophymindscience.org/index.php/phimisci/article/download/8946/8739/6110
- Aru, Larkum & Shine 2023 — https://pubmed.ncbi.nlm.nih.gov/37863713/
- Fang et al. 2025 — https://www.biorxiv.org/content/10.1101/2024.04.02.587714.full.pdf
- Solms et al. 2026 — https://www.ingentaconnect.com/contentone/imp/jcs/2026/00000033/f0020007/art00002?crawler=true&amp=&mimetype=application%2Fpdf
- McFadden 2025 — https://pubmed.ncbi.nlm.nih.gov/40636933/
- Wiest 2025 — https://repository.wellesley.edu/_flysystem/fedora/2025-06/WCFS_2025_WiestMichaleC_AQuantumMicrotubule.pdf

**Psychedelics and markers**
- Global workspace restructuring 2026 — https://www.biorxiv.org/content/10.64898/2026.09.28.755172v1
- Information restructuring 2026 — https://www.biorxiv.org/content/10.64898/2026.10.01.755915v1.full
- Mega-analysis 2026 — https://www.nature.com/articles/s41591-026-04287-9
- Siegel et al. 2024 — https://profiles.wustl.edu/en/publications/psilocybin-desynchronizes-the-human-brain/
- Martin, Cofré & Destexhe 2026 — https://www.nature.com/articles/s41598-026-67805-2
- Schartner et al. 2017 — https://www.nature.com/articles/srep46421
- Mediano et al. 2024 — https://pubmed.ncbi.nlm.nih.gov/38214686/
- Psilocybin TMS-EEG 2023 — https://www.cell.com/iscience/fulltext/S2589-0042(23)00666-1
- Ketamine PCI 2020 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7682856/
- DMT time-resolved 2026 — https://direct.mit.edu/jocn/article-abstract/38/6/1244/134751/Time-resolved-Neural-and-Experience-Dynamics-of?redirectedFrom=fulltext
- Entropy vs stimulants 2026 — https://www.medrxiv.org/content/10.64898/2026.01.15.26344193v1.full
- Carter et al. 2007 — https://www.researchgate.net/publication/43474993_Psilocybin_links_binocular_rivalry_switch_rate_to_attention_and_subjective_arousal_levels_in_humans
- Microdosing 2022 — https://www.nature.com/articles/s41398-022-02039-0
- Gallimore 2015 — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4464176/
- ALBUS 2025 — https://academic.oup.com/nc/article/2025/1/niae038/8011394
- REBUS to REBAS — https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11779827/
- Mouse priors 2025 — https://www.biorxiv.org/content/10.1101/2025.09.18.677110.full.pdf
- Electrophysiology review 2025 — https://www.biorxiv.org/content/10.1101/2025.07.05.663289v3.full
- Apical hypercontextualisation 2026 — https://www.sciencedirect.com/science/article/abs/pii/S0149763426003337
- Casarotto et al. 2016 — https://onlinelibrary.wiley.com/doi/pdfdirect/10.1002/ana.24779
- Casarotto et al. 2024 — https://onlinelibrary.wiley.com/doi/10.1111/ejn.16299
- Luppi et al. 2024 — https://elifesciences.org/articles/88173
- Hengen & Shew 2025 — https://pmc.ncbi.nlm.nih.gov/articles/PMC12374783/
- Algom & Shriki, ConCrit — https://eurekamag.com/research/100/290/100290997.php
- Cohen et al. 2020 — https://pmc.ncbi.nlm.nih.gov/articles/PMC7326348
- VAN/P3b meta-analysis 2026 — https://pubmed.ncbi.nlm.nih.gov/42734963/

**LLMs**
- Gurnee et al. 2026 — https://transformer-circuits.pub/2026/workspace/index.html ; https://arxiv.org/pdf/2607.15495
- Anthropic summary — https://www.anthropic.com/research/global-workspace
- Dehaene & Naccache 2026 — https://arxiv.org/abs/2612.30393
- GPT-2 critique — https://www.lesswrong.com/posts/GeKveaNdruATcj2Fj/even-gpt-2-passes-most-functional-global-workspace-tests
- Nanda review — https://www.lesswrong.com/posts/zFJ3ZdQwrTWE9jT5S/a-review-of-anthropic-s-global-workspace-paper
- Multi-hop follow-up — https://www.lesswrong.com/posts/pnDjvdo6cX2H7Ddsy/is-the-j-space-a-global-workspace-for-multi-hop-reasoning-an
- Zhang et al. 2026 — https://arxiv.org/html/2612.15303v1
- Dabir et al. 2026 — https://arxiv.org/html/2612.06539
- Rahbar 2026 — https://arxiv.org/abs/2608.05160
- Urbina-Rodriguez et al. 2026 — https://arxiv.org/abs/2601.06851
- Phua 2025 — https://arxiv.org/abs/2512.19155
- Li 2025 — https://arxiv.org/abs/2506.22516
- Berg et al. 2025 — https://arxiv.org/abs/2510.24797
- Content-agnostic introspection 2026 — https://arxiv.org/abs/2603.05414
- Mechanisms of introspective awareness 2026 — https://arxiv.org/pdf/2603.21396
- Shiller 2026 — https://eleosai.substack.com/p/llm-introspection-where-are-we-now
- Butlin et al. 2023 — https://arxiv.org/pdf/2308.08708 ; 2025 — https://philpapers.org/rec/BUTIIO
- Cacophony to hierarchy 2026 — https://arxiv.org/abs/2609.35618
- Digital Consciousness Model 2026 — https://arxiv.org/html/2601.17060v1
- van Rooyen 2026, Cross-Substrate Access Assay — https://arxiv.org/html/2609.22300
- Hoel 2025 — https://arxiv.org/pdf/2512.12802
- Can LLMs Get High? 2026 — https://www.researchsquare.com/article/rs-8682370/v1
- Temperature essay — https://www.interaliamag.org/articles/louis-mahon-psychedelics-and-language-model-temperature/

## Verification log (independent fact-check)

*Run 2026-12-25.*

**Limits of this check.** The shared web-search budget was already used up, and WebFetch and curl could not reach arXiv, bioRxiv or PubMed. Only GitHub was reachable. No paper was read at its primary source. "Confirmed" below means confirmed against a repository: either the primary artifact (the project's own code or results) or, where marked *secondary*, a third party's description of a paper.

**GitHub URLs.** All 27 URLs in the original report answered `git ls-remote`. None was removed.

| # | Claim checked | Verdict | Evidence |
|---|---|---|---|
| 1 | J-lens definition; `ignition.json` blend and 10–90% width | Confirmed | https://github.com/anthropics/jacobian-lens/tree/main/data/experiments |
| 2 | J-space band 38–92%, ~25 concepts, <10% variance; two-hop 54–70%; broadcast heads 0.54→0.09 | Confirmed, *secondary* | https://github.com/cnidrs/global-workspace-in-llms |
| 3 | Report swap 59% vs 5% | Corrected: top-5 success for a component with 6–7% of the vector's variance; models added | same |
| 4 | Synergy ablation 2.6× / 5.2×; maths 52.0% vs 56.4%; ρ 0.73–0.75 vs 0.44–0.50; reliability 0.14 vs 0.64 | Confirmed | https://github.com/philkre/synergistic-cores |
| 5 | Ignition Index: 12 models, 9.6-fold, Huginn 2.12× | Confirmed as the repo states them; caveats added | https://github.com/saman-rahbar/ignition-index |
| 6 | Qwen programme: 0/15 cells; norm vs impact; 12 lessons; MIT | Corrected: added that the repair was an assay failure and the selectivity result is exploratory | https://github.com/varchasayya-alt/llm-consciousness-indicators-negative-results |
| 7 | "Cross-Entropy Audit" (van Rooyen) | **Corrected:** the title is Cross-Substrate Access Assay | same repo, `research/literature/` (*secondary*) |
| 8 | Dehaene & Naccache commentary | Existence confirmed (*secondary*) as a unicog.org PDF. **arXiv 2612.30393 could not be verified**, nor the "refuting GNWT" remark | same; https://github.com/m9h/jacobian-lens |
| 9 | Phua: workspace lowers a PCI-like measure | Direction confirmed (*secondary*); 0.33 / 0.84 / 0.78 not verified | varchasayya repo, `literature_db.json` |
| 10 | Pythia: readable before causal (2612.06539) | Confirmed, *secondary* | https://github.com/NullLabTests/jlens-workspace |
| 11 | COGITATE: 256 participants, challenges to both theories | Confirmed, *secondary*; volume and pages not checked | varchasayya repo, `literature_db.json` |
| 12 | Concept injection ~20%, ~0% false positives | Confirmed, *secondary* | https://github.com/feliciachen01/Introspection |
| 13 | Prior-art repos: psychedelicLLM entropy 10.35→9.19 bits, sktrip, can_llm_get_high, HOT-LLMs placeholder; stated licences | Confirmed | the repositories themselves |
| 14 | Bandara et al. DCM reanalysis (offset ignition); TL;DR bullet depends on it | **Could not verify** | — |
| 15 | Only 3 of 36 open models show workspace signs | **Could not verify** | — |
| 16 | GPT-2 small passes four of five tests | **Could not verify** (the LessWrong post was unreachable) | — |
| 17 | Chis-Ciure Reach Principle (2611.06925) | **Could not verify** | — |
| 18 | P3b meta-analysis SMDs; VAN 0.37 | **Could not verify** | — |
| 19 | PCI 0.31, 100%/100%, 94.7%; Siegel 2024 >3×, 7 adults | **Could not verify** (matches the checker's background knowledge) | — |
| 20 | 92.3% (2020) | **Could not verify**; no matching source in the list | — |
| 21 | Carter 2007: ketanserin blocks hallucinations, not rivalry slowing (seed 8 rests on it) | **Could not verify**; read the paper before building seed 8 | — |
| 22 | Berg et al. 0.96 ± 0.03 | Direction confirmed (*secondary*); number not verified | varchasayya repo, `literature_db.json` |
| 23 | Claims marked [UNVERIFIED] ("225+ theories") | **Could not verify**; do not cite | — |
| 24 | "Nobody has done X" (gaps 1–10) | **Not properly tested**: no web search. Gaps 4, 5 and 7 narrowed; seeds 4 and 9 given prior work | see the gaps section |

**Highest-priority checks still to do** (in this order): items 14, 15, 16, 21, then 18, then a real search on gaps 1–5.

**Added as missed work:** the anti-selectivity studies on Qwen3; the OLMo-3 run of the Dehaene–Naccache tests; the looped-transformer J-lens paper; the recurrent-depth ignition paper; Pearson-Vogel et al.; the small-model introspection null; a further IIT commentary. This list is not exhaustive, because it came from GitHub literature lists and not from a search.
