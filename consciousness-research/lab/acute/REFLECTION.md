# What part of the dense advantage requires coherence inside the network?

**OPEN — same rank test, focus on the Qwen candidate in ROLLOUT.json.** Use only the retired development data from 242f284. A random eighth of units retains a projection onto the true displacement. Even if a mask looks worse, the cause could be its off-axis component interacting with the final probability readout, without any special cooperative effect between units inside the network. Test this possibility by reflection. This diagnostic keeps the original strong sparse comparator.

## Matched pair

Write d for the proposed local displacement. The usual sparse control at this same state is s, the masked d rescaled to the original length. Put c = ‖mask(d)‖/‖d‖ when d is nonzero and 0 otherwise.

    a = c d
    r = 2 a − s

Since s · d = c ‖d‖², s and r have equal length and projection onto d. Their off-axis components are negatives of one another. In the zero-mask case all three of a, s and r are zero. These statements hold for the same incoming float32 activation, before casting the perturbed signal to the model dtype. Verify numerically with python reflection_test.py. Each perturbed model recomputes its own d and c at every subsequent position and site. There is no synchronization to a target or other run.

Let D,S,R,A denote **final logits** of trajectories using d,s,r,a respectively. Form one extra endpoint M=(S+R)/2 before calibrating. Write F for the paired self-minus-name capture change measured after the same KL matching to clean as in PLAN.md. The following identity is exact by cancellation.

    F(D) − F(S) =
        [F(D) − F(A)]
      + [F(A) − F(M)]
      + [F(M) − (F(S)+F(R))/2]
      + [(F(R)−F(S))/2]

The terms are, in order, changing local strength, propagation of deviations from the local midpoint, final averaging before calibration and ranking, and imbalance between the two orientations. If the endpoint were affine in this trajectory parameter the second term would vanish. A nonzero second term can also result from normalization, altered future displacements, rounding or attention downstream. A nonzero third term needs no special integration inside the network. A large fourth term can indicate an asymmetry between many small changes and a sparse control. These are a decomposition under this specific pairing. Different pairs need not allocate the same contributions. Report the same decomposition without final calibration and separately for each role.

As a check independent of rank, center logit differences by their expectation under the clean model p in each prompt and compute the p-weighted RMS length across all prompts and tokens. Report ‖M−A‖/‖A−clean‖ in this norm. If the leading error is quadratic in the internal amplitude, this ratio should fall at lower amplitude.

## Development prediction

At this revision in acute/ run python reflection_pipeline.py for a synthetic packet test, and python smoke_rollout.py /tmp/backcheck following the small run in ROLLOUT.md. Use STUDY_MODEL=R bash remote.sh on a fresh worker. Run python check_rollout.py outputs/phase ROLLOUT.json R and python reflect_stats.py outputs/phase ROLLOUT.json R. All first winners must link back to Qwen validation. Keep the controls at seeds 1543, 2969, 6067 at both .10 and .05 amplitude and add 16 masks and Gaussian controls at seeds 12001 through 12016 at .10. All use .08 KL. Predict the second term has magnitude below .005 averaged over new masks, and at least 12 of 16 sparse and 12 of 16 Gaussian interactions are beaten by .005 at full internal amplitude. Predict median relative error over original seeds decreases at half amplitude. These are predeclared development checks against specific explanations. No mask may be selected for confirmation.

**Compute.** One more tagged g6e.2xlarge on-demand worker, same 85-minute job timeout, 100-minute hard shutdown and termination safeguards. Execute the previously locked word trajectories and this measurement in separate processes. Add $6 to the $60.60 cap for a cumulative ceiling of $66.60, pending actual observed termination times. No new confirmation run.

## Qwen results

At d474f81 run the commands above. Among the 16 fresh masks the matched interaction exceeds the mask by .005 in 12 cases, misses in four, loses outright in two. It beats every new Gaussian, minimum difference .01520. The advantage over masks averages .01426. Mean terms in order are .00084, .00007, .01101, .00234. The largest term comes from averaging endpoints **before** calibration and ranking. This term need not reflect nonlinear propagation inside the model. The small mean second term does not establish that logits are nearly linear. The median relative error over original seeds is .540 at full amplitude and .546 at half, contrary to the reduction prediction. For the calculation, select matched interaction rows from R.reflect.csv, compare dense minus noise, and group relative_error medians by amplitude and fresh. Use every mask. No choice of confirmation seed from this experiment.

## Gemma results

At 700413b run STUDY_MODEL=H bash remote.sh then python reflect_stats.py outputs/phase ROLLOUT.json H. Matched interaction averages .00541 above the 16 new unit subsets. Just 10 of 16 advantages reach .005, with three outright reversals. All 16 Gaussian comparisons meet this margin, minimum .00638. The four terms average .00107, .00103, .00436 and −.00105. As in Qwen, the largest mean term comes from endpoint averaging. Relative discrepancy medians over the original three masks rise from .4218 to .4239 when internal amplitude halves. The propagation prediction passes but both mask count and amplitude prediction fail. Compute from H.reflect.csv as for R. Positive direction over three selected-in-advance seeds is a much weaker claim than superiority to the mask distribution.
