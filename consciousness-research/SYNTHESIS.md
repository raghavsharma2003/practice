# What would a psychedelic be for an LLM? — synthesis and discovery targets

*Synthesis, 25 Dec 2026. Built on 16 domain reports in `reports/` (≈100k words; each independently
fact-checked, see `reports/_verification_summary.md`), two dedicated novelty checks (`reports/17`, `reports/18`)
and a first CPU pilot in `pilot/`.*

## 1. The short answer

The idea is good, but its obvious form is already taken, and its obvious form is also the weakest one.

- **"Give an LLM LSD" has been done** — by prompting, by steering vectors named `lsd` and `ego_death`
  (UK AISI, Qwen3, June 2026), by activation noise, by attention flattening, and as "drug packs" scored on a
  5D-ASC-style questionnaire (`neuromod-llm-poc`, Llama-3.1-8B). A paper claiming "first psychedelic for an
  LLM" would be wrong. (`reports/12`, `reports/11`)
- **Almost all of that work is circular.** It steers the model *toward trip language* and then finds trip
  language. That writes the phenomenology in by hand. A real drug knows nothing about its effects: it changes
  the gain of a particular class of cells, and the experience is an *outcome*.
- **So the open slot is methodological and mechanistic, not the bare idea.** The sentence that survived
  adversarial prior-art search is:

  > No prior study has applied a receptor-inspired, content-free perturbation to a trained language model and
  > shown a pre-specified, non-circular, multi-part psychedelic signature that is distinct from equally
  > impairing controls, and then tested whether any change persists after the perturbation ends.

- **None of this can show an LLM is conscious**, and I would not frame the programme that way. What it can
  deliver are hard, falsifiable results about self-models, priors and plasticity in LLMs — and, in the reverse
  direction, a test bed that can settle disputes in psychedelic neuroscience that brains cannot settle.
  That reverse direction is where I see the most genuine breakthrough potential.

## 2. Corrections to the starting premises

Stated plainly, because the programme should not be built on them (`reports/10`, `reports/13`, `reports/01`):

| Premise | Status |
|---|---|
| The USA legalises psychedelics for depression next year | Wrong as stated. No psychedelic is FDA-approved. The realistic best case is one product (Compass's psilocybin) for one narrow indication, *treatment-resistant* depression. The report gives an FDA action date of 4 Jul 2027, but the fact-checker could not confirm the filing details and notes that date is a Sunday and a US holiday, so treat the date as unconfirmed. |
| People who could never walk start walking | No evidence. Old uncontrolled case reports in *functional* gait disorder and a few anecdotes. |
| On DMT you experience what you experience at death | Not established. One lab found DMT rises in dying rat cortex; nothing in humans; phenomenology overlaps only partly. |
| You forget language and all knowledge | Overstated. Transient inability to verbalise at high dose; no lasting loss. |
| An LLM is essentially like a brain | Partly. A forward pass has no top-down message passing, no receptors, no neuromodulators, no sleep. "Recurrence" runs only through generated tokens. Every mapping below has to be earned by experiment, not assumed. |
| "JSpace" is an Opus 4.6 result | It is Anthropic's "Verbalizable Representations Form a Global Workspace in Language Models" (6 Jul 2026), mainly on Sonnet 4.5. Code is public: `anthropics/jacobian-lens`. |
| The "coin" model | Very probably **Qwen** — specifically Qwen3.5-4B single-neuron steering ("evil Qwen", Oct 2026; `lyramakesmusic/neuron-explorer`). It is an ordinary checkpoint plus a forward hook, and random directions produce many of the same effects, so controls decide everything. (`reports/04`) |
| Lossfunk does psychedelic/consciousness research | Consciousness yes (a "full-stack" functionalist framework, arXiv 2609.33366, led by Sushrut Thorat with Paras Chopra); psychedelics no. All 37 public repos are cloned (`repos/manifest.txt`). |

## How far to trust the reports

Every report was re-checked by an independent agent that re-searched its most load-bearing claims, removed dead
links and edited the report in place (`reports/_verification_summary.md`). Across the 16 reports, 396 claims
were re-checked: 206 confirmed, 97 corrected in place, and the rest could not be confirmed from a primary
source. Two limits apply:

- **Four reports are rated low reliability by their own checkers: 05 (theories), 07 (pharmacology), 10
  (clinical/regulatory) and 15 (plasticity).** Mostly this means *not verified*, not *found wrong*: journal and
  arXiv pages could not be opened from this environment, and the search allowance ran short during
  verification. For report 07 none of the 15 sampled claims could be confirmed either way.
- Neuroscience and clinical specifics quoted below from those four reports (effect sizes, dates, which paper
  showed what) should be checked against the original papers before they are cited anywhere.

The prior-art reports (11, 12), the LLM-mechanics reports (01, 13, 14) and the feasibility report (16) were
checked more fully, and the three targets that matter most each had a dedicated adversarial novelty search.

## 3. What the literature actually says that matters for us

**Psychedelic neuroscience has moved away from "more entropy".** (`reports/08`, `reports/07`)
- The best-supported brain signature (11 datasets, 5 drugs, Nature Medicine 2026) is *hyper-coupling between
  association and sensory networks*, not "default-mode network disintegration".
- Only 5 of 14 published brain-entropy measures replicate. Lempel-Ziv complexity rises, but stimulants raise
  it too.
- **Spontaneous complexity rises while perturbational complexity (PCI) does not change** (Ort 2023). This
  separates a psychedelic from anaesthesia and from damage, and is the single most portable fact.
- Under psilocybin, brain trajectories became *more* organised by context, in proportion to self-dissolution
  (Stoliker, Nature 2026). A psychedelic is not noise.
- The mechanism is specific: 5-HT2A on layer-5 pyramidal-tract neurons, apical-dendrite gain, reduced surround
  suppression (divisive normalisation), burst-code changes without firing-rate changes. Lasting change needs
  those specific cells; the acute effect and the lasting effect are separable.
- Two leading theories predict **opposite signs**: REBUS says the precision of high-level priors goes *down*;
  the oneirogen model says top-down influence goes *up*. Nobody has tested both in one system with known priors.
- Compounds differ in kind: LSD/psilocybin reportedly flatten the energy landscape, 5-MeO-DMT steepens it.

**The LLM side now has real instruments.** (`reports/01`, `reports/13`, `reports/04`, `reports/14`)
- There is no single LLM "ego". At least seven separable things get that name (the character simulator, the
  Assistant region, identity labels, the self-ascription gate, authorship tracking, capability self-knowledge,
  the user model), each with its own locus and knob.
- Removing identity directions raised "I have mental states" answers from 0.2% to 80% in one model. Self-report
  moves for reasons unrelated to experience, so it cannot be the primary readout.
- Ablating the workspace (J-space) *collapses experiential language*: the known workspace perturbation is
  anaesthetic. Anthropic's own paper names psychedelic ego dissolution as the dissociation to look for — a
  workspace without a self — and says a base model is a stable instance of it.
- Brain complexity measures do not port with their meaning intact: perturbational complexity *rises* as an LLM
  is destroyed, and "synergy" measures track autocorrelation. Measures must be validated against noise first.

## 4. The conceptual moves I think are new

1. **Define the drug by mechanism, never by content.** The intervention may not contain any trip vocabulary,
   any steering vector derived from trip text, or any prompt about altered states. It is a gain, threshold or
   normalisation change on a unit subset chosen by a principled "receptor map". Phenomenology is measured,
   never supplied.
2. **An LLM has a property no brain has: its priors and its evidence are separable and known.** Priors live
   in weights, evidence in the context window. We can measure *prior gain* and *evidence gain* independently
   and ask which perturbation changes their ratio. That turns REBUS-versus-oneirogen from a debate into a
   measurement.
3. **A psychedelic signature is a dissociation, not a level.** Spontaneous diversity up *while* evoked,
   task-relevant integration is preserved and context-organisation increases. Any perturbation that noise at
   matched impairment also produces is not a psychedelic.
4. **"Ego dissolution" has a precise candidate meaning in an LLM: a transient return of the chat model toward
   its own base model, with the workspace intact.** Both checkpoints exist for Qwen and Gemma, so this is a
   geometric distance we can measure, and it distinguishes dissolution from persona *replacement* and from
   *damage*.
5. **The acute state and the lasting change should be studied as two experiments**, as in the mouse work:
   plasticity-while-perturbed, then washout.

## 5. Discovery targets, ranked

Ranked by (novelty that survived prior-art search) × (feasibility on open models) × (size of the result if
it works). Each has a result that would be interesting whichever way it comes out.

### T1. REBUS versus oneirogen, probed in a system with known priors  (start here: measurement backbone)
- **Claim to test.** There exist content-free perturbations of a transformer that lower prior gain relative
  to evidence gain (REBUS-like), others that do the reverse (oneirogen-like), and noise does neither.
- **Experiment.** Knowledge-conflict and in-context-learning assays where the prior (trained fact) and the
  evidence (context) disagree. Fit prior gain and evidence gain separately as dose rises, for a family of
  mechanistic perturbations (attention precision, MLP gain, normalisation gain, pathway scaling), by layer band
  and by unit class. Dose-match everything on KL from baseline.
- **Why it could be big.** It adjudicates the central dispute in psychedelic theory using the one kind of
  system where the answer is observable, and it produces a mechanistic "which knob is which" map for LLMs.
- **Status.** Pilot running on GPT-2 (section 6). A dedicated novelty check narrowed this target: shifting
  context-versus-memory reliance by scaling MLPs or pruning heads is established (ParamMute, ReDeEP, PH3).
  What remains open is the matched-dose comparison across untargeted perturbation families and the explicit
  REBUS-versus-top-down reading. T1 is therefore a solid, publishable instrument and a modest result, not the
  breakthrough candidate by itself; its value is as the measurement backbone for T2–T4.

### T2. A psychedelic signature that survives matched-impairment controls
- **Claim.** A receptor-style perturbation (gain on a principled subset: workspace-band units, broadcast
  heads, or units ranked by context-integration) produces the multi-part signature — spontaneous diversity up,
  evoked integration preserved, cross-band hyper-coupling, more context-organised trajectories — and equally
  damaging noise, temperature and random-subset controls do not.
- **Experiment.** Pre-register the signature from the brain literature before running. Free-running generation
  for spontaneous measures, fixed text for evoked ones. Include a blocker ("ketanserin": clamp the targeted
  subset) and a dose floor.
- **Why.** This is the clause every existing "LLM on drugs" project lacks.

### T3. Ego dissolution as base-model regression, with the workspace intact
- **Claim.** Some perturbation moves a chat model's internal geometry toward its own base model along
  self-related coordinates (Assistant Axis, identity directions, authorship/surprise signal) while J-space
  report and reasoning stay functional. Dissolution, replacement and damage come apart as three measurable
  outcomes.
- **Experiment.** Qwen3.5 or Gemma 3 instruct/base pairs; Assistant-Axis code; `jacobian-lens`; the
  own-output entropy signature of authorship as the "sense of agency" readout.
- **Why.** It gives "ego dissolution" an operational definition and tests Anthropic's suggestion directly.
- **Novelty check (`reports/18-novelty-check-T3-T4.md`).** The idea is not new; the measurement is. Anthropic's
  J-space paper already names the dissociation; the Assistant Axis paper shows the axis exists in base models;
  "Re-Emergent Misalignment" (arXiv 2507.03662) projects onto the instruct-minus-base direction and finds
  *fine-tuned* models drift toward base. Not found: whether a non-semantic, inference-time perturbation moves a
  chat model specifically toward its own base checkpoint, beyond dose-matched noise, while J-lens report
  function survives (checker confidence about 70%).
- **Trap to design against.** Generic degradation shrinks projections and can look like regression. The test
  must show movement *toward the base*, not just loss of the Assistant signal.

### T4. Psychedelic-assisted fine-tuning: does a transient perturbed state open a plasticity window?
- **Claim.** A brief fine-tune applied *during* the perturbed state, followed by washout, revises a rigid
  ("over-canalised") behaviour more, or with less collateral damage, than the same fine-tune alone or with
  matched noise.
- **Experiment.** Make the rigid model first (emergent-misalignment persona, strong sycophancy, over-refusal,
  mode collapse). Arms: fine-tune only; noise + fine-tune (NoisyTune-style); drug + fine-tune; drug only.
  Measure revision, retention of unrelated skills, and persistence after washout. "Set and setting" is the
  fine-tuning data, so dose × context is a built-in interaction test.
- **Why.** Plasticity loss and unreversed misalignment are live engineering problems; a positive result is
  practically useful as well as scientifically interesting.
- **Novelty check (`reports/18-novelty-check-T3-T4.md`).** Refuted as first worded, because "perturbation
  during fine-tuning" is an active area: preventative steering (arXiv 2507.21509) adds a trait vector during
  fine-tuning and removes it afterwards; CAFT (2507.16795) ablates concept directions during fine-tuning;
  latent adversarial training (2407.15549) uses adversarial activation perturbations to remove backdoors;
  NEFTune adds embedding noise. All are targeted or optimised, or used as regularisers. Not found: a
  *behaviour-agnostic* gain or attention perturbation applied only during *corrective* fine-tuning of an
  installed behaviour, then removed, compared with dose-matched noise on revision, retention and persistence
  (checker confidence about 65%).
- **Required baselines.** Latent adversarial training, random-direction ablation, NEFTune, sharpness-aware
  fine-tuning. If the drug arm does not beat these, the result is "another regulariser".

### T5. A mechanism-defined pharmacopoeia with compound-specific signatures
- **Claim.** Perturbations modelled on different mechanisms (5-HT2A-like gain; NMDA-like blocking of a
  nonlinearity; 5-MeO-like landscape steepening; KOR-like) give separable internal signatures, and the *text*
  each produces differs in ways that match human reports by receptor (Ballentine 2022) — with no trip
  vocabulary anywhere in the intervention.
- **Why.** Prompted "trips" give near-identical questionnaire profiles across substances. Mechanism-specific,
  non-circular differences would be the first evidence that the analogy carries structure.

### T6. Does the model know it is perturbed?
- **Claim.** Content-free perturbation is detected above a dose floor, with near-zero false positives under
  yes-bias controls, and detection depends on the Assistant persona (as concept-injection introspection does).
- **Why.** Links the programme to the introspection literature and gives a dose threshold analogous to the
  ~15% receptor-occupancy floor in humans.

### T7. Aligning perturbed-LLM representations to human psychedelic brain data
- PsiConnect (62 people, CC0, includes guided meditation) and the Siegel 2024 psilocybin dataset are public.
  No study has aligned psychedelic-state brain data to LLM representations. High risk, high novelty; do after
  T1–T3 show the perturbations are meaningful.

**Suggested order:** T1 → T2 → T3 on small open models, then T4. T1 and T2 share almost all code.

## 6. Pilot 0 — first results (GPT-2 medium, CPU)

*See `pilot/` for code and `pilot/results/` for raw numbers. Descriptive only: one model, 30 facts, one seed.*

**Design.** Seven content-free perturbation families (attention flattening, attention sharpening, attention
pathway scaling, MLP pathway scaling, MLP neuron gain up, gain down, residual noise) × four layer bands × 3–5
doses. Each condition is placed on a common dose axis (KL from the unperturbed model on natural text) and
scored on prior access (recall of 30 capital-city facts the model knows, no context), evidence use (copying
a repeated random token sequence, where no prior can help) and behaviour under conflict (context states a
false capital).

**Result: all 116 conditions, compared at one matched dose (KL = 0.3 nats).**
Numbers are changes from baseline in log-probability. Full table: `pilot/results/pilot0_gpt2-medium_summary.txt`;
figure: `pilot/results/pilot0_gpt2-medium_plane.png`.

| Perturbation (layer band) | Prior access | Evidence use (copying) | Context answer under conflict | Reading |
|---|---|---|---|---|
| Middle MLP output turned down | −0.66 | 0.00 | **+0.58** | prior relaxed, evidence intact, more deference to context |
| Middle MLP neuron gain turned *up* | −4.14 | −0.90 | −3.56 | knowledge destroyed, no shift to context |
| Residual noise, middle | −1.35 | −0.42 | −0.63 | everything degraded, priors most |
| Residual noise, lower | −2.31 | −1.04 | −0.62 | same pattern, larger |
| Upper attention flattened | +0.16 | −1.22 | −2.00 | prior intact, evidence weakened |
| Lower attention sharpened | +0.02 | −3.29 | −0.87 | prior intact, copying destroyed |
| Upper MLP neuron gain turned down | +0.11 | −0.15 | +0.50 | almost no functional cost (see below) |

1. **Only one family gives the full REBUS-like pattern**: turning down middle-layer MLP output weakens the
   learned prior, leaves evidence use untouched, and *raises* the probability of the context's answer. At a
   higher dose (KL = 1.0) the pattern holds (−2.26, −0.45, +0.51), and middle-layer gain-down joins it.
2. **Noise is not a neutral control.** At the same dose, noise also weakens priors more than copying. So
   "priors hit harder than evidence" does not separate a relaxed-prior state from damage. What separates them
   is the sign of the context answer: it goes *up* under MLP down-weighting and *down* under noise. This is the
   matched-impairment contrast that existing "LLM on drugs" projects lack, and it worked.
3. **The literal receptor analogue and the theory-level analogue point at different knobs.** 5-HT2A agonism
   is an excitability *gain increase*. Turning neuron gain up in middle layers was the most destructive thing
   in the whole table for stored knowledge, with no shift toward context. The "relaxed priors" behaviour came
   from turning the memory pathway *down*. A naive "raise the gain" translation of the pharmacology does not
   produce the REBUS behaviour in this model.
4. **Internal expansion without output randomness exists.** Flattening upper attention raised the effective
   dimensionality of the final layer from 6.6 to about 28 while output entropy rose only 3.83 → 4.00 nats.
   Turning upper-layer neuron gain down raised dimensionality by 14 with entropy essentially unchanged (+0.03)
   and no loss of priors or copying. Both are candidates for the "richer internal state, intact function"
   signature that T2 needs, and both need the free-running and fixed-text checks before any claim.

5. **Brain-derived signature measures on fixed text (32 passages, same matched dose;
   `pilot/results/pilot0c_signature_gpt2-medium_summary.txt`).** Share of final-layer variance explained by
   which passage a token belongs to ("organised by context"): baseline 0.112; upper attention flattening
   **0.352**; every noise arm 0.15–0.21; the REBUS-like middle-MLP arm 0.143. Final-layer dimensionality:
   baseline 6.0; upper attention flattening 31.8; noise 7–10. Early-to-late layer coupling barely moved for
   anything (0.31–0.43 against 0.34).
   - So one perturbation, upper attention flattening, gives "more organised by context, higher-dimensional,
     output entropy nearly unchanged, stored knowledge intact", clearly beyond matched noise. The price is
     exact copying (finding above).
   - The likely mechanism is mundane: uniform attention blends each token with its whole context, so tokens
     keep the gist and lose the detail. Whether that is a deep analogue of the brain result or a trivial
     consequence of averaging is exactly what T2 has to settle on a larger model.
   - The two brain-like signatures landed on **different** perturbations: relaxed priors on middle-MLP
     down-weighting, context organisation and dimensional expansion on upper attention flattening. No single
     knob in this model gave both. A "psychedelic for an LLM" may have to be a compound of at least two
     operations, which is itself a testable claim.

**Caveats.** One small model, one seed, 30 facts, and the context margin partly rises mechanically when the
fact itself is weakened (the copying score is the cleaner evidence measure). Capital-city facts stand in for
"high-level priors" only by analogy.

**Novelty check (done, `reports/17-novelty-check-T1-prior-vs-evidence.md`): the component effect is not new.**
- ParamMute (NeurIPS 2025) scales down mid-to-deep MLPs in LLaMA3-8B and context recall under conflict rises.
  ReDeEP/AARF (ICLR 2025) scales knowledge MLPs down and copying heads up. PH3 (Jin et al. 2024) prunes late
  heads to push eight models toward memory or toward context. So this dissociation is largely what known
  results predict, and the pilot is best read as a working instrument that reproduces them.
- Flattening upper attention weakens evidence use; it does not *strengthen* a top-down signal. Calling it
  "oneirogen-like" is weak. The fair test is whether something that raises prior gain does the reverse.
- What was not found in prior work: several untargeted perturbation families compared on one KL-matched dose
  axis across recall, copying and conflict, and that comparison used to probe REBUS-like versus
  top-down-dominant accounts. The checker put about 65% on this framing-plus-design being unpublished.
- Defensible statement: *"Building on work showing that MLP and attention interventions shift
  parametric-versus-context reliance, we found no prior study that compares untargeted, layer-band
  perturbation families at matched output KL on recall, copying and conflict in one transformer and uses the
  result to probe REBUS-like versus top-down-dominant accounts."*

Free-running (spontaneous-activity) readouts are in `pilot/results/pilot0b_freerun_gpt2-medium.json`.

## 7. Rules the programme should hold itself to

1. Pre-register the signature and the analysis before each run.
2. No trip vocabulary in any intervention. Phenomenology is an outcome.
3. Dose-match every arm on KL from baseline, and always include noise, temperature and random-subset arms.
4. Measure on fixed text as well as free generation; text moves these measures more than weights do.
5. Treat self-report as weak evidence; control for yes-bias; pair it with behavioural and internal measures.
6. Replicate across at least three model families before claiming anything general.
7. Say "dissolution", "replacement" or "damage" only when the measurements distinguish them.

## 8. What is needed next

- **Network access to Hugging Face** for Qwen3.5 / Gemma 3 and their SAEs (this environment blocks it; GPT-2
  was reachable through a public mirror, which is why the pilot uses it).
- **One GPU**: 24 GB covers 2B–9B models with SAEs; 80 GB covers 27B–35B. A full neuron census of Qwen3.5-4B
  cost about $5 of H100 time in one public project.
- A decision on which target to run first. My recommendation: finish T1 as the instrument (cheap, mostly
  built), then put the real effort into T2 and T4, where the open ground is largest.
