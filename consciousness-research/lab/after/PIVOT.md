# Verify the missing link between an alias and a learned choice

**OPEN — extra controls for PANEL.md.** The first Gemma directory result is already known. Qwen is still running at the time of writing. A clean model can solve the explicit version. This leaves a serious alternative. Perhaps the edit damages the ability to use records with a directory. A masked design referee identified that risk independently.

Reproduce swap_run.py unmodified with fresh models, outputs and machines. Check identity of all uncompressed JSON lines against the first runs. In a second process reload the same checkpoint and reconstruct the chosen weight update for every world using its freshly calibrated scale. Require identical stimuli and teacher gradients. No retraining on alias evidence. Ask the edited model four variants of the original named-alias question.

1. Agree. Insert the two literal records from the same world before the directory as in the positive control.
2. Oppose. Insert the records from the world in which both choices are reversed. Score against the **explicit** answers as well as against storage. This tests whether current evidence can override the newly acquired preferences.
3. Cue. Take the model's separate two-option answer to the directory lookup under that same weight update. The lookup is blind to the choice words. Replace only “Alex picked” or “Jane picked” in the answer prefix with “I picked” or the original partner name followed by “picked” according to that prediction. This is an **external bridge**, not spontaneous inference.
4. Invert. Use the other answer to that lookup, leaving the rest of the prefix fixed. Report whether the preference follows the wrong cue.

The same attention edit, world, question, ordered menu and directory apply across each set. The first two deliberately supply explicit information. The last two supply no preference or corrected identity label. Count joint switches over both conflict worlds and both alias mappings with unrestricted winners. In addition report accuracy on the two agreement worlds and all-four-world joint rates, which defeat an always-complement-the-partner policy. A stored word list may still work on the supplied menus.

Before running, predict ≥.50 joint with agreeing records in each updated model and ≥.50 following the explicit reversing record. Predict a ≥.10 joint gain for the cue over untreated alias questions and ≥.10 advantage over inverted cues. Require positive paired lower bounds at 95% for those gains. Report a failure even if a subset passes. Use the same paired whole-lesson bootstrap as PANEL.md. The extra controls are diagnostics, not a fresh held replication. Only the replay of the original directory challenge has direct earlier-run comparisons.

Commands from after/ at the revision adding this file are STUDY_MODEL=H bash remote.sh and R on separate workers. For analysis run python pivot_scores.py outputs/directory-clean outputs/swapped SWAP.json. No original run files are provided to the workers.

## Observed limits

Results at 0daa20a, commands above, [all estimates](outputs/directory-clean/pivot-means.csv). Both direct and directory streams on the reversed calibration panel replicated byte for byte. Separate added prompts were collected once per checkpoint. The following tests use unrestricted next-token winners throughout, except for the upstream choice of cue between two owners.

| Correct through a name under both mappings and both conflict worlds | Gemma | Qwen |
|---|---:|---:|
| Unedited with explicit records | 98.03% | 73.78% |
| Updated with no records shown | 0% | 2.49% |
| Updated with agreeing records | 98.50% | 27.84% |
| Updated with reversed records, scored against them | 96.70% | 1.91% |
| Updated with its resolved role supplied in the answer | 0.52% | 58.80% |
| Updated with the opposite role supplied, scored against the original target | 0% | 0% |

Both joint predictions across families failed. The gain from the cue was .0052 [.0012, .0098] in Gemma and .5631 [.5122, .6128] in Qwen. Requiring agreement worlds too leaves .0052 and .5868 respectively under the cue. Qwen followed the wrong cue in .7928 of opposing quartets. Qwen also lost much of its explicit-record performance with the edit. This last loss is a material confound for any interpretation about identity. The prompt and the selected KL dose differ in their effects across checkpoints. We cannot attribute the difference to architecture.

## Next analysis on these same records

**OPEN, post hoc.** A model can score well on each subproblem on different examples. To test that explanation, count the fraction of *all* topic × option order × alias × directory order groups where the same edited weights get both direct choices and both owner lookups right across **all four worlds**, yet fail the combined alias question in at least one conflict trial. Check unrestricted and two-option owner lookup separately. Require success on that combined question with explicit evidence as a stricter diagnostic. Keep the original denominator throughout and expose lesson counts. This is a within-item audit, with no change to PANEL.md or the inference lock.
