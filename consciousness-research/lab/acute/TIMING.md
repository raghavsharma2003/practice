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
