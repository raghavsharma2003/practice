# Adversarial checks

These are AI referee checks in separate sessions with fresh context, not external peer review. Each reviewer was told to assume error, given one failure mode and a restricted file list, and asked to avoid outcomes and the state log. Scope and findings below are my summaries. Protocol and code reviewers could infer the hypothesis. A separate data-only reviewer saw paired anonymized columns with neither protocol context nor arm identities. No model or prompt was removed.

| Failure mode | Inspection and disposition |
|---|---|
| Circular intervention | Passed. Positive rescaling forces entropy up but does not force proximity to a particular target. The internal hook uses prompt activations with no base signal. Discovery informed choices, including gain and layers. |
| Dose | Passed for the actual scored distributions. A separate synthetic check of matching agreed. The guarantee applies to the affine logits defined in REPRODUCE.md. A fresh FP32 head evaluation could round differently. KL is one notion of impact. |
| Damage | Passed for the counterexample. It shows that a generic change passes. It cannot establish preserved sampling performance, a changed identity or a functioning global workspace. Unconditional probability for the donor color fell despite perfect accuracy. |
| Text | Initial conditional pass due to right-padding assumption. Both tokenizers defaulted right. Explicit mask checks, fixed and bare token identity checks and arm-native EOS truncation in 2daf7f7 passed blind reinspection and reproduced all original files. Named-person counterparts change grammar and semantics. For example item 16 changes the interlocutor. They do not isolate self-reference. |
| Yes bias | Passed for reciprocal forced choices, no yes/no items. Merely demoting the original color could beat it pairwise. Check unrestricted donor hits separately in summary.json. Even these only establish a local information channel. |
| Seed selection | All locked IDs used. Review identified the Gaussian seed offset. Replaying literal seeds kept the gate. Dependence of shared masks across rows limits uncertainty statements to these draws. |
| Metric bug | Reviewer independently enumerated small order faces, reported agreement and found extreme zero-dose endpoint exceptions. Fixed and blind checked again at 2daf7f7. Run python test_ceiling.py for independent conic checks with ties, budget and degenerate tests. At displacements of order floating-point roundoff, treat budget tolerances numerically. |
| Path estimator | Separate outcome-blind inspection of paths.py, tree.py and the sampling law passed. Reviewer independently enumerated a toy coupled process. The two terminal IDs remain distinguishable. A short sampled-sequence ratio is not an unbiased distance estimator. |

## Anonymous row reanalysis

From the files at 5b18795 the reviewer saw only unmodified distances and seven shuffled arms, one matrix per model. The request specified the paired bootstrap and asked whether any column passed against every other column. The reviewer found exactly one winner in each, columns 4 and 3 in Smol and Qwen. Unmasking identified the sham both times. The nearest competitors were columns 6 and 7, respectively. The independently returned estimates and intervals matched the primary summary to the reported precision. The reviewer also found no single deletion broke the margin.

Replay the shuffled order and the additional post hoc last-word clustering check with `python robustness.py` at the commit introducing that script. See results/robustness.json. Clustering identical final stem words partly addresses shared lexical structure. It cannot turn a hand-built prompt list into a random population sample. Both masked tests and the clustering check reuse the original data.
