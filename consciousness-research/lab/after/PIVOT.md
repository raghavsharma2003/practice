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

## Same-item audit results

The post hoc question above was recorded at 043deb1. From after/ run `python same_item.py` at the revision adding [the group counts](outputs/directory-clean/same-items.csv) and [the lesson counts](outputs/directory-clean/same-lessons.csv). Original panel at 3607f13, replay plus diagnostics at 0daa20a. Every count below has the same denominator of 1,728 groups per model. These are repeated prompts on 36 lessons, **never 1,728 independent samples**. They exhaust this test batch.

| Joint event | Gemma | Qwen |
|---|---:|---:|
| Direct correct on both roles in all four worlds and owner top token correct under both mappings in every world | 744 | 30 |
| Above and at least one wrong combined answer in conflict | 744 | 28 |
| Above failure but all eight combined answers correct with the agreeing records shown | 734 | 13 |
| Above failure but all eight correct with the externally resolved role supplied | 9 | 21 |
| Direct and owner correct, allowing strict two-option owner lookup | 744 | 953 |
| This relaxed condition and at least one wrong combined answer in conflict | 744 | 928 |
| Relaxed failure but all eight correct with agreeing records | 734 | 236 |
| Relaxed failure but all eight correct with role supplied | 9 | 587 |

Gemma had full-vocabulary failures of composition with correct components on every lesson. For all 744 such groups, every combined answer was on the menu. In 518 groups, all eight answers followed the partner regardless of identity. Qwen's strict two-option lookup excludes ties. Its unrestricted component result covers just four lessons. Fear of selective post-edit damage is warranted given the low explicit-record scores in Qwen. A correct component on one prompt need not be available inside a second forward pass.

### Can the answer prefix alone select whose choices are returned?

This pattern was noticed after inspection. Keep the directory, question and menu identical. For the same alias, consider both mappings and all four worlds. Count only if **all eight** top tokens with “Alex picked” or “Jane picked” match the first-person record and **all eight** with “The choice was” match the partner record. This requires the winner to reverse on every conflicting trial and stay correct in every agreeing trial. It cannot be achieved by always picking the opposite word, always picking one position or applying a monotone temperature to the original logits.

| Qwen, over all groups | Full-vocabulary transitions | Two-option transitions | All winners on menu in both formats |
|---|---:|---:|---:|
| Ordinary | 0 | 1 | 890 |
| Projected | 373 | 720 | 948 |
| Matched Gaussian | 0 | 92 | 40 |
| Matched random units | 1 | 94 | 34 |
| Unedited with explicit records | 0 | 0 | 1,009 |

The unrestricted effect in Qwen occurred in 35 lessons, with 152, 90 and 131 groups per seed in lock order. Of the 373 groups, 287 also had perfect direct choices and strict two-option owner lookups, just eight with unrestricted owner lookups. The reverse transition had zero groups. Gemma had zero in either direction by either rule. Two-option counts require strictly higher probability on every trial. The random controls often lose the ability to stay on menu, an important limitation of the full-vocabulary contrast. The two-option contrast reduces this concern. The selection of this pattern **after** seeing outputs and its absence in Gemma preclude a confirmatory cross-family claim. Answer prefix effects could reflect syntax, subject cues, length or token identity. There is no evidence here of experiencing either role.

Use `python example.py` for the [first Qwen example](outputs/directory-clean/example.txt) in archive order passing even the unrestricted component check. The two answer lines are separate completions. The words shown as the first-person and partner choices are the assignments in the corresponding weight updates. No preference text accompanies the directory.

### Blind check

A separate AI reviewer received only two packets of anonymous probabilities, winning IDs and prompt strings, with the identity fields, proposed effects and auxiliary condition labels removed. The reviewer inferred mappings from text. Its [independent implementation](review/same/independent.py) and [counts](review/same/counts.txt) agree on the component failures, auxiliary recoveries and unrestricted prefix transitions in the selected arm. This does not check the training code, every comparator or the later two-option transition analysis. It does not make the post hoc result confirmatory. In the unblinding, k is Qwen and p is Gemma, a is cue, b agree, c inverted cue and d reversed records. The reviewer also verified that exchanging the cue and reversing the records have different targets in the agreement worlds.

```bash
packet=$(mktemp -d)
python same_packet.py "$packet"
cp review/same/independent.py "$packet"
(cd "$packet" && python independent.py) | diff -u review/same/counts.txt -
```
