# Starting message for the lead researcher (GPT, in Codex cloud)

*Draft 2, 26 Dec 2026. Paste everything below the line as one message. The goal line is a proposal for the
owner to confirm or change first.*

---

/goal Show that a content-free, mechanism-defined perturbation of an open chat model loosens its assistant
persona (moves it toward its own base model on self-related measures) while its ability to report and reason
stays intact, by a margin that beats dose-matched noise and random-unit controls, on at least two model
families and three seeds. Done only when the code, the results and the state file are committed and pushed.

You are leading this research project. The deep thinking, the choice of route and the final judgement are
yours. Nobody will direct you while you work. The owner and a supporting Claude session will follow your
commits and will only speak if you stop, circle or drift.

THE GOAL.
- The line above is the proposed target. "Done" means: the effect is measured with a number you fixed in
  writing before the run, the difference from the noise control has a confidence interval that excludes zero,
  it holds on two model families and three seeds, it is re-run from clean, and it has survived a blind
  referee.
- You may replace it. If you find a more meaningful, novel and verifiable problem anywhere in the territory
  of psychedelics, human consciousness and language models, take it. Rewrite the goal line in `STATE.md` in
  the same exact form (what is shown, measured how, against which control, by what margin, over how many
  seeds) and commit that before you spend on it.
- Not the goal: showing that a model is conscious or has experiences (nothing here can); making a model
  produce trip-like text; a survey; a polished paper.

WHY IT DESERVES YOUR BEST.
- A psychedelic changes a brain's sense of self and its beliefs through one mechanical change to one class of
  cells. A language model has a persona, learned priors and incoming context. What loosens them, and how, is
  unknown and now measurable.
- The instruments exist as of 2026: Anthropic's workspace lens (public, ported to open models), the assistant
  axis, persona vectors, introspection tests, official feature dictionaries for Qwen and Gemma.
- Anthropic's workspace paper itself names psychedelic ego dissolution as the dissociation to look for, a
  workspace without a self. We found nobody who has tested it.
- A language model's priors and evidence are separable and fully observable, which no brain offers. Disputes
  in psychedelic neuroscience that brains cannot settle might be settled here.
- It is within reach: a small pilot already runs and already shows structure (below).

WHERE THE WORK STANDS.
- Repository `raghavsharma2003/practice`, folder `consciousness-research/`. If that folder is missing from
  your checkout, fetch branch `claude/jolly-ptolemy-pdhzxy` and start from it.
- Your folder is `consciousness-research/lab/`. `lab/STATE.md` begins with `RESUME HERE`.
- Read `SYNTHESIS.md` first. Then `reports/12`, `13`, `01`, `14`, and `17`–`18` (novelty checks).
  `reports/_structured_results.json` has every report's findings, gaps, repos and datasets.
  `repos/CATALOG.md` lists 258 relevant repositories; `repos/clone_all.sh` fetches them.
- The toy: `pilot/` is a working perturbation bench on GPT-2 medium (116 conditions, compared at a matched
  dose measured as KL from the unperturbed model). Commands are in `pilot/README.md`.
- Supplied premises you need not redo:
  - Turning down middle-layer MLP output weakened learned facts, left in-context copying intact and raised the
    context's answer under conflict; matched noise lowered all three (`pilot/results/*_summary.txt`).
  - Flattening upper-layer attention raised final-layer dimensionality about fivefold and the share of
    variance organised by context about threefold, with output entropy almost unchanged, beyond matched noise.
  - No single dial gave both. Raising neuron gain, the literal copy of the drug's action, only destroyed
    knowledge.
  - One model, one seed, no intervals: a working instrument, not a finding.
- The dictionary so far. The empty rows are the research target.

  | In the brain | In a language model | Status |
  |---|---|---|
  | Learned expectations | Weights, especially MLP memory | Known (ParamMute, ReDeEP, PH3) |
  | Incoming evidence | Context, read through attention | Known |
  | The self | Assistant persona; assistant axis; identity directions | Instruments exist |
  | Global workspace | J-space, read by the Jacobian lens | Instrument exists; replication on open models mixed |
  | Receptor on one cell class | A principled subset of units to perturb | **Empty** |
  | A drug state distinct from damage | A content-free perturbation whose signature beats matched noise | **Empty** |
  | Ego dissolution with awareness intact | Persona loosened toward the base model, workspace intact | **Empty** |
  | Lasting change after the trip | Easier retraining while perturbed, persisting after washout | **Empty** |

FACTS, NOT DIRECTIONS.
- "First psychedelic for an LLM" is taken many times over. Those projects steer toward trip language and then
  find trip language. If any trip vocabulary enters the intervention, the outcome is written in by hand.
- Self-report is weak evidence. In one model, removing identity directions raised "I have mental states"
  answers from 0.2% to 80%. Injection raises "yes" answers to unrelated questions too.
- Generic degradation shrinks projections and can look like a return to the base model. Movement must be
  shown to be toward the base, not merely away from the assistant.
- Noise is not neutral: it also weakens priors more than copying. That asymmetry alone separates nothing.
- Brain measures do not carry their meaning across. Perturbational complexity rises as a model is destroyed;
  Lempel-Ziv complexity saturates under forced input; synergy measures track autocorrelation.
- Text moves these measures more than weights do. Measure on fixed text as well as free generation.
- Single-neuron "evil Qwen" effects are real, and random directions produce personas about as often (15.4%
  against 15.6% in one test).
- A valid negative result: at matched dose, on two model families, the difference between every perturbation
  family tested and the noise control has an interval that includes zero. That would show the idea does not
  work as stated, and is worth reporting.
- Four background reports (05, 07, 10, 15) were only partly verified. Check a source before leaning on a
  number from them.

REFERENCES, each with what it does not give.
- Anthropic, "Verbalizable Representations Form a Global Workspace in Language Models" (2026), code
  `anthropics/jacobian-lens`: a report readout. Not validated selectivity on open models.
- Assistant Axis (Lu et al. 2026), `safety-research/assistant-axis`: a lever for the persona. Not a reliable
  gauge; one preregistered test found no advantage over random directions for tracking drift.
- UK AISI `llm-self-steering`: drug-named steering vectors with placebo arms. Not a content-free perturbation.
- `cneckar/neuromod-llm-poc`: the closest prior art. Its steering text paraphrases its own questionnaire.
- ParamMute, ReDeEP, PH3: context-versus-memory control by component. No matched-dose comparison across
  untargeted perturbations.
- Preventative steering, CAFT, latent adversarial training: perturbation during fine-tuning. All targeted or
  optimised, none behaviour-agnostic.
- Bredenberg et al., oneirogen hypothesis: a graded dose in a trained network. Not a transformer.
- Read the recent literature yourself, widely, including neuroscience and other fields, and redo the novelty
  search for whatever you choose. Ours was limited.

HOW TO WORK.
- You have a completely free hand. Nothing here binds you: keep it, question it or replace it.
- Go deep rather than wide; stay with the hard point. Start from the smallest setting where the effect is
  real, then transfer. An intermediate signal at reduced scale shows the idea works before the final numbers.
- If the tool you need does not exist, build it. Change the language of the problem if that helps.
- Run up to 4 workers in parallel when that does not lower quality. Do not split one delicate analysis.
- Be your own hardest critic. ESTABLISHED means written out, re-run from clean, and survived a blind referee
  told to assume an error, one failure mode each: circular intervention, dose mismatch, damage mistaken for
  the effect, text confound, yes-bias in self-report, seed selection, a bug in the metric.
- If the first unresolved step has not changed over several checkpoints while notes pile up, step back.
  Before more work, ask whether the step is exactly what the next one needs and is true as stated.

RESOURCES AND LIMITS.
- Compute: AWS, $500 in total. Credentials are in the environment as `AWS_ACCESS_KEY_ID` and
  `AWS_SECRET_ACCESS_KEY`. This repository is public: never print them or write them into any file, log,
  notebook or commit.
- AWS does not stop at $500 by itself. Your first AWS action is a budget alarm. Tag everything you create
  `project=psy-llm`. Terminate instances when idle; check for running instances at the start and end of every
  session. Record cumulative spend in `STATE.md`. Stop paid work at $450.
- The account holds other work. Create your own resources and never modify or delete anything you did not
  create.
- Models are your choice. Qwen3.5 (0.8B to 9B) has chat and base versions and official feature dictionaries
  for 2B and 9B; Gemma 3 is the best-instrumented family.

PERSISTENCE. Do not stop and do not ask. If something is unclear, decide, note the decision and go on.
Partial results are steps, not stopping points. If your memory is shortened, re-read `RESUME HERE` and
continue. Take as long as you need.

HOUSEKEEPING. One branch, folder `consciousness-research/lab/`. `STATE.md` kept current, `RESUME HERE` first,
most important first, each item labelled ESTABLISHED or OPEN, every number with the command and the commit
that produced it. Write down the expected result and the threshold before each paid run. Commit and push
after every checkpoint; that is how the owner follows you. No write-up until the goal is reached.

You know this terrain better than we do. Trust your judgement.
