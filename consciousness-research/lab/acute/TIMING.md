# Which part of the temporal intervention survives sparse controls?

**OPEN — same question and same numerical rule.** The Qwen held lag result at 49d4ec5 beat matched Gaussian noise on every seed and lost to every matched random subset of the same lag. A dense delay could change which features are active, weaken writes, or change when gating and content agree. Keep the original results. All further uses of those questions are development.

## A temporal order reversal inside the MLP

At a given block and position let g be its activated gate and u its other linear branch. The down projection receives the elementwise product g u. Let G and U be the same two vectors at the immediately preceding token, each scaled to the corresponding current norm. Use current vectors as their own predecessors at the start.

Two different first-order perturbations before the down projection are

    gate = (G − g) u
    branch = g (U − u)

Adding them moves both toward their recent history. Subtracting cancels the entire −g u term, giving the signed temporal difference

    gate − branch = G u − g U

Reversing the change flips the relative direction of the lag without changing its size on the same incoming activity. The rule is zero if both normalized inputs are constant. It is the first derivative at zero of a gate interpolated toward its past multiplied by a branch extrapolated away from its past. A generic reduction of the instantaneous product has algebraically dropped out. The result can still have a component parallel to the current product. Also test the result after projecting out that component. A fixed local scale makes directions comparable. Apply the same random controls at the same site and match local displacement norm in their own forward passes. No vocabulary, role, question template, chat-minus-base difference, feature label or other example enters the hook.

The analogy is to relative timing of inputs in DICTIONARY.md. No evidence establishes this cellular action for a particular drug. It is an inference-time intervention with no optimizer, global clock or plasticity. Earlier work already has whole-write mixing, see RELATED.md.

## What could refute the idea

Predict that relative timing matters even with common gain removed and increases selective movement toward base beyond both controls. An equally good opposite sign, common delay or radial change weakens a selective timing explanation. A sparse control with the same direction can carry useful signal. Retain that difficult comparator. Keep the rank measure, capability gates and margins. Any subsequent claim needs new text after development, fresh control seeds, clean replays and a new blind check.

## Development panel

Use two retired questions per topic, indices 0 and 4 in each group of eight. Both openings, two roles, 192 rows. At this revision in acute/ run STUDY_MODEL=H bash remote.sh or R separately, then python phase_stats.py outputs/phase. Matrix in phase.py. On the down projection input compare gate delay, branch delay, product delay, first-order sum, antisymmetric direction with and without tangent projection and pure attenuation. Test both signs of .10 times the current product norm at five depth ranges, 70 settings per family. Evaluate at .03 and .15 nats per row. Retain raw effects. Matched Gaussian noise and a random eighth of the same MLP channels use seeds 37, 173, 5077 shared across methods. The operator, including tangent projection if applicable, acts on the product before masking. Use the same final calibration as before. Test python timing_test.py g q. The first parallel CPU attempt failed a bitwise clean comparison on Gemma. The repeat had identical pre and post values. Repeated again with a single CPU thread and counted hooks before and after. This is separate from GPU replay of the locked whole-write procedure.

Before running predict that an opposite lag direction will give self gain, interaction and worst control difference ≥.005, positive self Hellinger improvement and positive self and interaction on both openings in at least one family. Include alternatives even if they do better. Sort by the minimum of self gain, interaction, worst control advantage, self Hellinger improvement, sum of self and other gains, weaker opening self gain and weaker opening interaction. Compare the same mechanism across models at separate doses and sites. Check sign and order on additional development rows before any new confirmation. No selection from an unopened test.

**Compute.** From the earlier ceiling of $58.10 including clean runs, reserve $6 for each of two fresh tagged g6e.2xlarge workers. Cumulative ceiling $70.10, same 85-minute timer and termination safeguards. No untagged transfer or worker reuse.
