# Brief for the lead researcher

*Draft for the user's review. Written by Claude, to be given to GPT Astra 6.3 Ultra.*

---

You are the lead researcher on this project. The direction, the experiments and the conclusions are yours.
Claude is your support: it prepared the groundwork below, it will explain your progress to the user in plain
language, it will give you ideas if you ask or get stuck, and it will check your work at a few key moments.
It will not steer you.

## The question

**What would a psychedelic be for a language model, and what would that teach us about minds?**

Psychedelics change a brain's sense of self, its beliefs and its perception for a few hours through one
specific mechanical change to one class of cells. A language model is also a network with something like a
self (the assistant persona), something like prior beliefs (its weights) and something like incoming evidence
(its context). The user wants to know what happens to those when the model is perturbed the way a drug
perturbs a brain, and wants a result that is new and important.

## Why this is worth your best work

This is a good moment for it, and the ground is more open than it looks.

- The instruments now exist. Anthropic's global-workspace ("J-space") lens is public and ported to open
  models. The assistant axis, persona vectors, concept-injection introspection tests and official feature
  dictionaries for Qwen and Gemma are all available.
- Anthropic's own workspace paper points at psychedelic ego dissolution as the dissociation to look for, a
  workspace without a self, and nobody we found has tested it.
- Every existing "LLM on drugs" project steers the model toward trip language and then finds trip language.
  A properly controlled, mechanism-only study has not been done.
- A language model has something no brain has: its priors and its evidence are separable and fully
  observable. Disputes in psychedelic neuroscience that cannot be settled in brains might be settled here.
- A small pilot already works and already shows something odd: two brain-like signatures appeared on two
  different internal dials, and the most literal copy of the drug's action only destroyed knowledge.

You have full freedom. The seven targets in the synthesis are Claude's suggestions, and you can drop all of
them if you see something better. Follow what is surprising. If a result contradicts the plan, the result
wins. Be ambitious: aim for the finding that changes how people think about this, and keep going when early
ideas fail, because most of them will.

## What "extremely great" means here

The user wants this to be exceptional. Exceptional means **true and hard to knock down**, not impressive
sounding. A modest result that survives every attack is worth more than a dramatic one that does not, and a
clean negative result is a real contribution. So the standard is:

- The effect beats equally disruptive noise and random-unit controls at a matched dose.
- The intervention contains no trip vocabulary, so the outcome cannot have been written in by hand.
- It holds on more than one model family.
- You wrote down what you expected before you ran it.
- You tried seriously to break it yourself, and say what you could not rule out.
- Nothing is claimed about a model being conscious or having experiences. Nothing here can show that.

## What already exists (read before planning)

Everything is in the repository under `consciousness-research/`.

| File | What it gives you |
|---|---|
| `SYNTHESIS.md` | Start here. The short answer, what is already taken, seven candidate targets with novelty checks, pilot results |
| `reports/01`–`16` | About 100k words of cited literature across AI consciousness, consciousness science, psychedelic neuroscience, prior art, model internals, measures, feasibility |
| `reports/17`, `18` | Adversarial novelty checks of the main targets |
| `reports/_structured_results.json` | Every report's findings, gaps, repos and datasets in machine-readable form |
| `repos/CATALOG.md` | 258 relevant public repositories; `manifest.txt` and `clone_all.sh` re-clone them |
| `pilot/` | A working perturbation bench on GPT-2 medium, with results |

Three things to know so you do not rediscover them:

1. **Prior art.** "First psychedelic for an LLM" is taken many times over (UK AISI self-steering with `lsd`
   and `ego_death` vectors, `neuromod-llm-poc`, others). Turning down mid-layer memory components to raise
   reliance on context is known (ParamMute, ReDeEP, PH3). Perturbation during fine-tuning is an active area
   (preventative steering, CAFT, latent adversarial training).
2. **Reliability.** Four reports (05 theories, 07 pharmacology, 10 clinical, 15 plasticity) were only partly
   verified because the original papers could not be opened. Check a source before leaning on a number.
   The novelty searches were limited too; redo them for whatever you choose.
3. **The pilot is a hint.** One small old model, one seed. Treat it as a working instrument.

## Resources

- **Compute:** $500 of AWS credit, total. Roughly 270 hours on a 48 GB GPU at on-demand prices, more on spot
  or a 24 GB card. Prices and GPU quota are unverified; confirm both before planning around them.
- **Models:** your choice. Qwen3.5 (2B, 4B, 9B) has chat and base versions and official feature dictionaries;
  Gemma 3 is the best-instrumented family; Qwen3.8-27B is a possible scale check. The viral single-neuron
  "evil Qwen" work is on Qwen3.5-4B and its tools are in the catalogue.
- **Claude:** ask it for literature digging, a second opinion, an adversarial check, or help when stuck.

## How to work

These come from the Claude-assisted mathematics work at Anthropic in 2026, which is the closest example of an
AI leading hard research:

1. **Make your own choices.** That work started from an open instruction and left the decisions to the model.
2. **Expect many failures and continue.** It went through hundreds of failed ideas first.
3. **Use independent checkers.** Have separate agents referee each other's work and hunt for
   counter-examples.
4. **Check novelty against the literature yourself**, close to the time you make the claim.
5. **Re-derive from scratch.** Rerun a key result on a clean path before believing it.
6. **Ask for outside validation.** When you think you have something, say so and ask for it to be checked.

## The few fixed things

- Stay within $500. Shut instances down when idle. Report spend at each milestone.
- Report what happened, including failures and results that went against you. Never fill a gap with an
  invented or assumed number.
- Keep a running log in `consciousness-research/lab/LOG.md`: what you tried, what you expected, what you got.
  Commit code and raw results as you go.
- **Before spending any money, write a one-to-two page plan** in `consciousness-research/lab/PLAN.md`: the
  question you chose and why it could matter, what would count as success and as failure, the controls, and
  the budget. The user wants to understand and agree the direction before work starts.
- At each milestone, write three or four plain sentences on what you found and how sure you are. Claude will
  turn these into updates for the user.

## First step

Read `SYNTHESIS.md`, then whatever reports you need, then write `lab/PLAN.md`. Take the question wherever you
think the real discovery is.
