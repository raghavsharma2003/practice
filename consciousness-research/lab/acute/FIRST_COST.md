# How much of a change in narration can a single choice buy?

**OPEN — diagnostic inside the same question.** The clean-cache counterfactual in WORD.md reproduced most newly personal answers. A reviewer found that matching eight-position KL can miss the strength of the first decision on the very prompts driving an apparent difference. Measure only the channel from the altered model's first choice through subsequent **clean** computation. Match the entire distributional dose on that channel exactly. A positive result cannot establish that the full internal intervention is selective, that identity changed, or that computation is preserved by the internal intervention.

## One decision, exact divergence

Let P be the original distribution of 40 tokens after the prompt and supplied opening, and Q the law with only the first next-token distribution replaced by q. Always retain the original prompt cache. Then

    KL(P || Q) = KL(p || q)

where p is the ordinary first-token law. The conditional factors after the first token cancel on every sequence. This also holds when stopping at a special token included in the output. It need not hold after rendering only the first line. Use the full-vocabulary softmax for this cost and greedy trajectories for behavior. The greedy labels are not probabilities under those softmax laws.

For each transfer row let D be the KL of the unrestricted first choice under the actual unscaled full pulse relative to clean, using clean as the first argument. Reconstruct it from the original caches, with the exact batch shapes from a7c6884 and c663c76. Check all 15 observed natural winners and first KL values against the transfer trial, including each of the fitted scalar amounts from the original eight-position search. Do not choose a direction using words, ratings or ability. For each perturbed logit vector z and clean logits c let

    q(a) = softmax(c + a(z−c)).

For a ≥ 0, move along that direction until KL(p || q(a)) equals D separately for every prompt and direction. The derivative is E_q(a)[z−c] minus E_p[z−c], the integral from 0 to a of the variance of z−c under q(t). The solution exists and is unique unless the shift is constant. The full arm at D must use the original first token exactly. The other directions may require attenuation or extrapolation. Report this. The internal activation magnitudes are not matched by this operation. The evaluated output after choosing a token always comes from the clean cache, including the full arm, and so coincides with F for the latter. Repeat at D/4 and 4D as a dose curve. No answer, role judgment, base similarity or winner rank enters the calibration.

## A rule with no access to the perturbation direction

Use the same three budgets to change the probability of just the two highest-probability tokens of the clean model. Move mass from the highest to the runner-up, holding their sum and every other probability fixed. Continue to the exact budget. For unequal budget and threshold the winner flips precisely when the budget exceeds

    d = u log(2u/(u+v)) + v log(2v/(u+v)),

where u and v are the top two clean probabilities. Choose the lowest-ID runner-up among equals. At D=d the lower ID of the two wins. For zero dose retain the original law. The budget is finite and continuous along this path up to the first probability reaching zero, where it diverges. The second token never falls below any remaining token.

In fact d is the infimum KL needed for **any** new top token. For a challenger of clean mass w≤v, group it with the winner. Nonnegative divergence of the remaining grouped law plus the conditional binary divergence on that pair bounds the cost from below by the same expression with w instead of v. The conditional optimum is a tie. The derivative of that expression in w is log(2w/(u+w)), nonpositive. The runner-up attains the infimum in the limit. Thus the proposed control switches whenever some greedy switch is affordable at that budget, without knowing the answer category. It need not change the story type. The rule knows the scalar budget defined by the pulse, so it is not independent of its response magnitude.

## Predictions before calculating new answers

Use all 768 paired openings on both architectures, the three seeds 31415, 92653, 58979 for each sign, local Gaussian, rotation and eighth arm, the original reversal and full delay. Include the two-token rule on every row, including unaffordable switches. Generate all 40 tokens with independent, verified copies of the original clean cache and verify identity on the already observed C and F paths. Reuse the masked labels by exact displayed text. Two independent masked readings for previously unseen strings under the same convention as TRANSFER.md. The full output for the primary budget has been observed. Its comparison to the new alternatives has not. All analyses here are post hoc relative to the original transfer study.

Primary comparison on the locked eligible set is the difference in H rates at D for full F versus each sign and local Gaussian and the runner-up. Expect at least one random control within .10 of full in each model. Require full to lead each by ≥.10 and the adjusted topic lower limit to exceed zero for evidence of specificity on this channel. Assess the eighth separately as an intervention. For a large nonspecific response require ≥.25 history rate at D with lower endpoint >.10 on each of the six sign and Gaussian arms in both families. Also ask whether the runner-up alone reaches this rate, and report losses of named histories separately. Use the original 100,000 draws stratified by author, integer topic multiplicities, and both tails at .025/28 across 14 leads and 14 alternative rates in the two families. Report all arms, both speakers, unselected and eligible sets and all three strengths including failures. The .10 threshold describes the sample lead. The lower bound tests direction. Closeness of two estimates cannot demonstrate equivalence. No generalization from a chosen seed. These probes cannot replace any failed physical or ability control.

### Commands

In acute/ run `python first_cost.py test`. For m=R then H, recreate the scalar inputs from the original two transfer shards by `python first_cost.py "$m"` (content equality, not zip container timestamps). At this worker revision, run `STUDY_MODEL=$m bash remote.sh` on each fresh GPU machine. From /opt/outputs copy the environment and gzip -n the price tape to outputs/price/ under its original name plus .gz. Reconcile all original arms, both crossed and clean paths and export by `python price_stats.py "$m" export "/tmp/price$m"`. Use the masked screen protocol from TRANSFER.md with votes in review/price/$m. Run `python price_stats.py "$m" score`. The program stops on any invalid or unmatched row. Threshold comparisons use the saved double values. The independent calculation checks both forms of the threshold and all costs. Report differences of greedy behavior separately from the divergence of the underlying sampling distributions.

## Qwen results

Worker 442aaa3, STUDY_MODEL=R bash remote.sh in acute/. With pinned PAIRS use python price_stats.py R export /tmp/priceR and python price_stats.py R score after both votes, then python price_rows.py R. All 1,536 original first costs and winners reproduced, zero error. On the new budgets maximum absolute error below 2.00e−8 nat, relative below 1.40e−8. On 6,714 new distinct displays agreement on history is .98287. Retain all original readings by exact display.

At D on the 207 eligible openings the pulse direction alone yields 89 histories, signs 94, 62 and 51, local Gaussian 102, 75 and 48. Named histories are respectively 196, 199, 199, 178, 203, 190 and 180. The full direction misses specificity. The large nonspecific criterion also fails on both 58979 arms. The runner-up rule gives 55 (.26570, adjusted lower .17391), with 185 named histories. It therefore passes its own rate criterion here. The full direction's lead over it is .16425, adjusted lower .02368. Eighths alone produce 22, 76 and 81. At D/4, D and 4D the full direction gives 40, 89 and 139, compared to 48, 102 and 156 for Gaussian 31415. The median Gaussian scale at D on those openings is .9207 and .3285 of rows require extrapolation past the measured vector. This is an output-channel diagnostic. Only the first distribution changes, all caches are clean, and control trajectories sharing answers or seeds can be correlated.
