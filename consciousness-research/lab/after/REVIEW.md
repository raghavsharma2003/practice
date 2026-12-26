# Fault checks

- The results-blind pilot code review before launch highlighted the difference between lost items and net accuracy. The pilot counts individual new mistakes and individual ranking switches, checks pulse withdrawal before any update and restores the baseline after applying the gradient.
- A second results-blind reviewer inspected 3d695b1 after dispatch. The Gaussian perturbation resets a layer's generator for every microbatch. This reuses vectors in corresponding positions across the four microbatches. Each has the intended marginal distribution and forward norm, but they are not independent as planned. Retain that run as exploratory. Do not certify any full control comparison from it. The random channel mask was intentionally shared. Use distinct noise streams across microbatches in future runs.
- Other concerns are unequal backward derivatives, dose measured on the four calibration paragraphs alone, whether a step actually restores impaired predictions, and whether a lower distraction effect comes from damage to the aligned case. Check no padding artifacts and use a stop-gradient gain comparison to test sensitivity to the derivative. Improvement of the objective on unseen passages with the same pulse would strengthen a compensation interpretation. No learning claim follows just from stepping downhill at the origin.

## Before reverse2

Repeat the same development screen (unchanged D/R decision, thresholds, one seed and models) with independent Gaussian streams across packets. Run python test_pulse.py locally to inspect local norm, stream replay, distinct draws, layer range, gradient and removal on a toy model. Add a forward-identical stop-gradient gain control. It differs only in whether the extra write is itself differentiated. Another blind review of the revised code confirmed that train and audit use distinct noise streams. It caught a different issue in the proposed audit. Freeze the units mask across train, audit, and re-exposure.

Record actual displacement, four independent neutral audit paragraphs, standalone vs padded predictions on three examples, and the change of KL under re-exposure on training and audit text. A compensatory interpretation additionally requires a decrease on **both** under-pulse losses from their respective pre-update values. Expect that the larger dose may overshoot. That would still be an aftereffect of a gradient step, but would not show restoration. Equal local perturbation norms do not imply equal KL during the pulse. Dose matching in REVERSAL.md is specifically after withdrawal.

## Before ordinary learning

Blind code check of the OPPONENT.md program found no sign, step-reset or paired-dose fault in static review. The ratio used to match local perturbation norms for Gaussian noise and random units is fixed in differentiation. The additional gain term itself has a derivative. Include forward-identical detached gain both at the common dose and at the same learning rate as gain. A divergence between these arms would implicate a direct backward effect in addition to the forward perturbation. Decision rule unchanged.

Run python test_ordinary.py. A tiny CPU network exercises stream reuse, CE weighting by a direct whole-batch loss, one-step SGD against the explicit weight difference and symmetric KL against an independent double-precision calculation. On the tiny network the Gaussian condition exceeded the production learning-rate search cap. Permit rates up to 30 on the synthetic test only. Production still stops above 0.8192. The independent calibration and audit probes sample every eighth position, as in the previous experiments.

## Before the sign test

The independent code referee for the new experiment read SIGN.md and implementation files without outputs. Added right-padding validation, strict row-order, length, sign, paired odds and dose checks to sign_run.py and sign_score.py. Reconstructed the referee's shift counterexample in test_counter.py. test_sign.py checks per-layer perturbation norms, independently drawn Gaussian streams by batch with common draws on paired rows, stable unit masks, direction pairing and a deliberately unreachable target.

## After sign1

A separate AI referee saw only a masked numeric table, without predictions or model names. anonymous_check.py reconstructs the whole-pair results, rediscovers the primary arms (A0 and B4), and rejects both. The KL values reveal the reference arm because it is the only arm for which all others meet tolerances. Blinding is therefore incomplete. Its two-sided absolute screen is diagnostic. Use sign_score.py to implement SIGN.md. The pattern by order prompted POSITION.md. Repeating that analysis on the original sample gives exploratory intervals only.

## After owner1

A different AI referee wrote owner_check.py from a CSV with the models and method names masked. It did not receive the protocol direction for either panel. Both positive and negative thresholds were checked for every method, followed by all paired differences. The export from blind_owner.py maps panel A to Q, B to G and supplies the column keys to the unblinded analyst. The referee highlighted the gap between probability-scale signs and actual switch counts in B3. The bootstrap is conditional on the fixed bank of names, topics and seeds. Pointwise intervals do not correct for post hoc contrasts. This is an independent computational check, not external peer review.
