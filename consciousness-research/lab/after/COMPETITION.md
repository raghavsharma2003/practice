# Mechanisms for the same question

**OPEN**. Follow LEARNING.md, ATTACKS.md and the goal at 5f03744. This is development. No score in this matrix can constitute confirmation. Keep the primary text, assignment, outcome and preservation gates fixed. This plan was written while the first workers reported calibration, before their outcomes were downloaded.

## Hypothesis

In a shared network, two signals can be distinct on input but compete because they change the same outputs. Generic centering over all inputs would ignore that competition. In each projection collect final-position presynaptic activities a_i and downstream sensitivity d_i of a one-token logit gap. Let Kij = cos²(d_i,d_j). Reindexing the options reverses d_i but preserves K. Form a local eligibility signal

    u_i = a_i − λ Σ_j Kij a_j / Σ_j Kij
    ΔW ∝ Σ_i s_i sigmoid(−s_i gap_i) d_i u_iᵀ

The model still learns the targets given by the supervisor. Only the transient rule sees the exposure batch. The weight matrix is the sole carrier of the aftereffect. If different writers to the same output share a component, subtraction may reduce their interference. The alternative is suppression of learning even where records agree. These are different outcomes of the same manipulation. We will keep the latter visible. No assumption of a homologous brain mechanism. [Prior work](MOTIVE.md) rules out broad algorithmic priority.

## Comparison

The 45 settings in more_learning.recipes include six anchor conditions, graded subtraction (λ = .5, .8, .95 and 1), pooling neighborhoods over layers, more localized neighborhoods with cosine to the eighth power, upstream rather than downstream similarity, projecting out the common subspace, and divisive conditioning of the residual. A different principle, tangent preconditioning, solves a damped Gram system across final-position parameter gradients to compensate directly for cross-example effects. Cross these operations with constant and prediction-dependent teaching errors where specified. Constant operates on signed targets with equal magnitude. Retain independent input-covariance, mean subtraction and error compression controls. All share one-step storage and evaluation. Reference full uses all positions.

Each recipe faces two tests on the same four worlds. First calibrate each step to 0.010 nats using the original search and 5% development tolerance. Then assign all four worlds their common geometric mean **raw** scalar and recompute the same answers. This secondary intervention deliberately allows neutral dose to vary. It removes differential rescaling of the partner gradient when the first record flips. It does not replace the primary test.

Caching is confined to recomputation of an immutable earlier prefix of **the same** evaluation inputs. No training activations can enter this prefix. Validate final hidden states bitwise during construction. Compare permuted and single-world runs against the batched outputs for the first full update in every configuration on both families. Log single-world differences, require the full permutation check, verify clean rollback. Run python competitive.py to compare the tangent kernel with dense gradients and reindex every option independently. Run python suffix.py q cpu and python suffix.py g cpu for clean/edited/rollback comparisons against recomputation on small models.

**Predictions before runs.** The downstream-neighborhood family should improve mean conflict margins for both taught roles versus the final-position baseline without costing more than .05 of either own effect versus full. A promising recipe must also reduce mean absolute leakage by .05 versus full at the same site with no partner worsening, increase joint switches, and retain a positive leak reduction at the common scalar. Use the same three development seeds. Report failures as well. Among promising rules prioritize the smaller of the two families' reductions, then partner reduction. Site choice is exploratory and will be recorded before launch. Hold out the actual assignment test, matched random controls and independent seeds.
