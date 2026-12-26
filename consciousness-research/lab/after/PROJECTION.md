# Suppress shared components only during acquisition

**OPEN — focused follow-up of the common lead in ceb75cf.** Keep the question at 5f03744, the endpoint and thresholds in LEARNING.md and the falsifiers in ATTACKS.md. This entire stage is development. The three example sets have been used repeatedly.

The operation is defined in competitive.py, project:0.95:equal. Within each late routing output projection, form the presynaptic batch A and final-token downstream responses D. Use row-normalized squared cosines of D to give weighted averages C of the inputs, including the diagonal. Set U = A − .95 C and suppress components aligned with the space of the neighboring means once more,

    U' = U − U Cᵀ (C Cᵀ + λ I)⁻¹ C,     λ = .1 mean diag(C Cᵀ).

Write the sum of the outer products of each signed response with the corresponding row of U'. The learning signal is the gradient of a signed option gap without the prediction-error magnitude. This amounts to modifying relative credit given to weak and strong prior expectations and reducing the contribution of features shared by overlapping responses. Only the changed parameters persist.

### Precommitted challenge

Run projection.py on both workers before the unchanged generalize.py studies. Use 0.001, .002, .003, .0045, .006 and .010 nats. Include full and final-position ordinary updates, equal-magnitude final-position gradient alone, the projected update, Gaussian, random-eighth and reassignment shams on its input change as defined in COMPETITION.md, suppression without the projection, and projection with original prediction errors. Random controls use the **same uniform teaching magnitudes as the candidate**. The ability and partner tests are mandatory. A step shared across all four worlds is a diagnostic. It cannot substitute for matched neutral dose. Retain all outputs on calibration misses. A repeated unrestricted transfer test with menu removed and a near wording test travel alongside every comparison. Single-world and permuted evaluations on the cleanly taught full and projected updates at .003 and .006 quantify numeric sensitivity. No real-time text sampling is used.

At .003 and .006 test both assigned roles with equal verb endings including “preferred” and “would prefer,” the mixed exposure batch, an answer with no identity cue, a pair of named speakers, and the equal-inventory counterexamples described in EXPOSURE.md. Compare full, equal, projection, Gaussian and random units. Varying both names and teaching morphology removes the trivial distinction based on the final verb. In all conditions use the same main 'picked' transfer test appropriate to the intervention on the cue.

**Expected result before launch.** At some shared sub-.010 dose expect leakage reduction ≥.10 versus full, ≥.05 versus Gaussian and units with higher joint and both own effects within .05 of full and ≥.15 in both families, subject to the 5% development dose filter and ≤.05 loss in factual and arithmetic accuracy. Require actual partner reduction vs all three. If multiple doses clear, prioritize the smaller dose. If none clear, identify which prerequisite fails. Expect first-person selectivity to transfer less well to two names and to weaken substantially with equal-inventory twins. A vocabulary-only or pronoun-only effect must be labeled accordingly. The stronger claim of learning which person chose which option on which day needs positive joint improvements over full on the twins under both step policies. A positive development score motivates a separate lock and held confirmation. No seed, condition, dose or control here provides independent evidence after selection.

### What if each example only competes with itself?

Post hoc algebraic ablation identified while c7be5c1 runs. In the preceding equation set the neighborhood matrix to the identity, so C = A. The first step leaves .05 A. The second gives

    .05 [I − G (G + λ I)⁻¹] A = .05 λ (G + λ I)⁻¹ A

where G = A Aᵀ. This follows by expanding I = (G + λ I)(G + λ I)⁻¹. The damping is exactly .1 times the mean diagonal of G. So restricting comparisons to self at every layer gives precisely the existing ridge:0.1:equal update, times a common scalar. This is a matrix identity over reals. Neutral calibration absorbs the constant in exact arithmetic. The computed ridge ablation avoids subtracting nearly equal matrices in finite precision. There is no claim that the stochastic worlds have identical calibrated step sizes.

Run python identity_control.py from after/ for a direct dense check with mutually orthogonal response vectors and a readout of the development comparison. ridge:0.1:equal removes between-example comparisons in the neighborhood matrix, although the subsequent ridge inversion itself still uses the batch. local:0.95:equal removes the second projection. project:0.95:ce restores the usual prediction-error magnitude. All three are mechanistic controls, supplemental to matched Gaussian and random units. They help distinguish the effect of changing which examples interact from that of suppressing high-variance directions and that of equalizing error. The empirical effects were found during selection.
