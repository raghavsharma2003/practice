# Psychedelics × LLM consciousness — research programme

Question: **what would a psychedelic be for an LLM, and what would that teach us about consciousness?**

**Start with [`SYNTHESIS.md`](SYNTHESIS.md)**: the short answer, corrections to the starting premises, what is
already taken, seven ranked discovery targets with their novelty checks, and the first pilot result.

## Layout
- `SYNTHESIS.md` — conclusions and discovery targets.
- `reports/` — 16 cited domain reports (≈100k words): AI consciousness (Anthropic J-space, the wider field,
  Lossfunk and independents), human consciousness science, psychedelic pharmacology / systems neuroscience /
  phenomenology / clinical evidence, prior art on psychedelics in neural networks and in LLMs, LLM self-model
  mechanics, portable complexity measures, plasticity analogues, feasibility. Each ends with an independent
  fact-check log. `reports/17` and `reports/18` are adversarial novelty checks of the main targets.
  `reports/_verification_summary.md` gives the fact-check tallies; `reports/_structured_results.json` holds
  every report's key findings, gaps, repos and datasets in machine-readable form.
- `repos/CATALOG.md` — 258 public repositories found, with one-line descriptions, grouped by topic.
  `repos/manifest.txt` — exact commits of the 289 repos cloned for study (the 258 plus all of Lossfunk's);
  `repos/clone_all.sh` re-clones them (about 31 GB).
- `pilot/` — a CPU-only "LLM pharmacology" dose-response bench on GPT-2 medium, with results.
