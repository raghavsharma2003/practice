# A sharp ceiling for a single confused speaker

**OPEN — before reading any CHANNEL.md outcomes.** A model could change its mind once about who is talking, then act consistently on that assignment on all branches. That explanation imposes a joint limit on the entire distributions of narration and report even when errors are asymmetric, the model is stochastic and reports need not be calibrated. This is an additional test of the existing experiment. Preserve the original design and its tests.

## Null for one prompt pair

Fix all text except the speaker and let S be the original fair binary speaker. W is the ordinary unperturbed law of a free answer for each speaker. Allow **any** stochastic reassignment from S to one binary Z. The resulting narrative Y must have the ordinary law W given Z. The direct report D can have any conditional law given Z. Neither channel may use S except through Z. Conditional independence of Y and D from each other is unnecessary. There need not even be joint observations. Each question, treatment and random mask gets its own reassignment and report channel. This permits a systematic inversion and a perfect report of the inverted role. It excludes extra role information reaching one branch directly and it assumes no change in the conditional narrative law. Ordinary wording effects, altered style or damage could break the latter condition.

Let I₀ be the mutual information of the clean narrative channel W under uniform input, in bits. Let Iᵧ and Iᴅ be information about S in the **treated** narrative and report. Then

    V = I₀ − Iᵧ + Iᴅ − 1  ≤  0.

This holds for any length, from one token to a whole response, with the same observation rule applied to both narrative laws. No text judge or assignment of a correct story is required. A positive value falsifies the single reassignment explanation. A nonpositive value need not identify a reassignment that works. On a bank with positive average V, at least that fraction of pairs must violate the bound since no single value exceeds one. This concerns prompt pairs, without implying anything about the fraction of affected tokens or parameters.

## Proof

Write a and b for the probabilities of Z=1 in the two inputs and p=(a+b)/2. Relabel the two latent states and their narrative laws together if necessary so that p≥1/2, which leaves I₀ unchanged. Write F(t) for the conditional entropy of Z given Y through the same W at input prevalence t. F is concave, since a mixture of input priors generates the mixture joint law and conditioning on the mixture component can only decrease conditional entropy. It vanishes at both endpoints.

By data processing Iᴅ ≤ I(S;Z). The Markov property of the story and the chain rule give

    Iᴅ − Iᵧ ≤ I(S;Z | Y) = F(p) − [F(a)+F(b)]/2.

At fixed sum 2p the bracket is minimized at an extreme by concavity, so it is at least F(2p−1)+F(1). By the chord from 0 to p,

    F(2p−1) ≥ (2p−1) F(p)/p,
    F(1/2)  ≥ F(p)/(2p).

Thus Iᴅ − Iᵧ ≤ F(p)/(2p) ≤ F(1/2) = 1−I₀. Equality is attainable for **any** W by taking Z=D=S. This proves sharpness as a bound on the information difference. It does not assert optimality at fixed report accuracy.

One cannot simply say the uniform prior maximizes F. For a binary narrative with output-one probabilities 0 and 1/2, F(t) = h(t)+t−h(t/2), where h is binary entropy. At 1/2 the derivative is 1−log₂(3)/2 > 0. An independent checker identified this counterexample to the shortcut and provided a second proof. For 0<p<1 the reversed binary channel from Z to S mixes a bijection with probability |a−b|/[4p(1−p)] and an input-independent law otherwise. Revealing this independent flag bounds I(S;Z | Y) by this probability times F(p). Now use |a−b| ≤ 2(1−p) and the same chord.

There is a direct mathematical antecedent. [Simić, On a convexity property, Proposition X, equation (1)](https://arxiv.org/pdf/1605.04014#page=2) bounds the midpoint Jensen gap for a continuous convex function on an interval by its gap at the endpoints. Apply it to −F on [0,1]. The gap at a,b is I(S;Z|Y) and the endpoint gap is 1−I₀ after division by two. The ceiling is an application of a general result. No priority claim for a new inequality.

## Lock before the first data

Use the 384 pairs in each CHANNEL.md run. Use first-decision information exactly, and the 16-token estimate with all three frozen sampling streams. Direct report information is the exact first decision of the ordinary report. Show full, all three signs, all three local Gaussian and all three random-eighth arms. Compute V in all ten and full V minus each of the nine comparisons. Predict positive mean V of at least .05 bit on 16 tokens in the full arm of each architecture. Require a strictly positive adjusted lower bound on each mean both for simulation error and for the original topic resampling. Test a further full advantage of ≥.05 over each sign and Gaussian draw by the same criteria and require all primary dose checks before any claim of specificity. Keep strengths, failures and control successes. For the exact first decision count pairs exceeding .01 and .05 bit individually, using all 384 as denominator. This is a lower-dimensional diagnostic and cannot rescue a miss at 16. Report positive excess averaged with every nonpositive pair set to zero for first-token measurements only. Clipping noisy 16-token estimates would bias the result.

For 16 tokens evaluate simulation uncertainty **on the fixed set of prompts** separately from the topic intervals. For V the simulated part X is information on the clean sampled message minus information on the treated one. For a contrast it is comparison minus full as clean cancels. In either case X is in [−1,1]. Add the exactly known report term to the resulting lower bound. Treat the 1,152 independent uniform streams across prompts and sampler seeds as Monte Carlo randomness, retaining all coupling within an index. A joint pseudorandom seed construction approximates this mathematical sampling assumption. This is not a sample of 1,152 independent questions.

For a proposed upper limit u on the average of the expectations use the product over i of 1+λ(Xᵢ−u). Each factor is positive for −1≤u≤1 and 0<λ<.5. Under the hypothesis independence makes the expected product the product of expected factors. Their arithmetic mean is at most one so their product is too. Average the products for λ in {1/128, 1/64, 1/32, 1/16, 1/8, 1/4, .49}. By Markov's inequality reject for a value ≥38/.05. Invert by bisection for a one-sided lower confidence endpoint. The union bound covers 19 means and differences per family regardless of shared streams between arms. For question resampling use the .05/38 lower quantile of the prespecified topic means separately. The latter is a bootstrap approximation on a small designed bank. Neither interval quantifies generalization to new random masks.

The mathematical ceiling and the experimental result have separate status. A single failed narrative channel could reflect nonspecific corruption. A high information report could be literal copying. Neither alone establishes a shift of persona or intact reasoning. This experiment is about a specific behavioral account.

## Commands

In acute/ run python binary.py test. Check 441 asymmetric binary kernels against 256 narrative channels each with two report choices (225,792 combinations). Test equality for both bijections and the perfect report, a one-bit violation when the assumption fails, the expected product for unequal independent Bernoulli variables by full enumeration, and subtraction of control means and offsets. Use python binary.py H and R with the pinned tokenizers after validating the 31180ac streams as in CHANNEL.md. The columns above01 and above05 count the corresponding first-decision quantity, so they count violations only when contrast is V. Read passed as a statistical check only. Verify the separate dose requirements and the original tests from the other files.

For the version of record of the convexity bound see [Simić, Kragujevac Journal of Mathematics 40(2), Proposition 2.1, equation (2.1), page 167](https://imi.pmf.kg.ac.rs/kjm/pub/kjom402/kjm_40_2-3.pdf#page=2).

## How much violation could narrative damage explain?

**OPEN — sensitivity analysis before data.** Let Z be an arbitrary binary reassignment as above. Now allow report a direct path from S or some other source of role information. Allow the actual treated narrative Y to differ from the ideal narrative Y* drawn from the clean W given Z. Write ε for the mean over the two roles of the total variation between the actual narrative law and the law predicted by this mixture, for the entire observed answer. This is a hypothetical departure, not the measured KL on teacher-forced positions.

For the ideal narrative, I(S;Z)−I(S;Y*) ≤ 1−I₀ still holds. By the chain rule I(S;D) ≤ I(S;Z)+I(S;D|Z). Couple Y and Y* maximally within each S, so disagreement E has probability ε. Conditioning additionally on E can decrease H(S|Y) by at most h₂(ε). On agreement the two conditional entropies given E coincide, and on disagreement their difference is at most one bit since S is binary. Thus I(S;Y*)−I(S;Y) ≤ h₂(ε)+ε. It is also at most one bit. Consequently

    V ≤ I(S;D|Z) + min{1, h₂(ε)+ε}.

The conditional information here refers to the additional information available in the report given the hypothetical assignment. It is not a localized causal pathway. The argument needs only a joint law for S,Z,D consistent with the specified reassignment, and the marginal narrative channels given S. Concavity of the penalty extends the bound to averages across prompt pairs with ε replaced by its mean.

If the narrative channel premise holds exactly, any positive V lower-bounds how much direct report information escapes a single assignment. Conversely if report uses Z alone, invert the penalty to lower-bound average narrative departure. For example a .10 bit excess is compatible with this bound once total variation reaches about .0112. This bound alone cannot rule out small shifts in language. Use the 16-token simultaneous simulation lower limits on the fixed bank, including all controls. In acute/ run python bypass.py test and then python bypass.py H R after binary.py. The test checks the inverse at 1,000 evenly spaced values. Report the implied residual bounds under hypothetical departures of .001, .005, .01 and .02.

## How many messages would have to change?

Before inspecting CHANNEL.md outcomes add a sensitivity test on the probability scale. Keep the previous tests intact. Let T₀ and T be the total variation between the two possible speakers' narrative distributions, clean and treated, respectively. Let r be the actual treated direct report information in bits. For any single binary reassignment followed by the original narrative channel W and **any** report channel, let eY and eD be the mean over both speakers of total variation between the predicted and actual treated distributions for each task. They are minimum disagreement probabilities in couplings of predicted and actual outputs at a given speaker, averaged over speakers. They measure error relative to this explanation, not damage. Then

    eY + T₀ eD ≥ (r T₀ − T) / 2.

The right side also lower bounds eY + eD. Indeed the predicted TV between speakers for the narrative is exactly |a−b| T₀ by linearity, and for the report at most |a−b| by contraction. The actual TVs differ from these predictions by at most 2eY and 2eD by triangle inequalities. Actual report TV is at least r. For a balanced input the TV is the expectation under the mixture of |2p−1| for posterior p, and mutual information is the expectation of 1−h₂(p) which is pointwise no larger by convexity. Eliminate |a−b|. A fair latent role, clean perfectly distinct narratives and perfect reports, but identical treated narrative laws, can attain .5 on both sides. With an exact report channel fit the bound is on the narrative error alone. There is no claim that the observed report itself must be via a particular physical pathway.

Use the same three draws and terminal convention as above to estimate T by averaging |tanh(L/2)| for the final log likelihood ratio L, and similarly for T₀. Average the **signed** right sides before taking any positive part. No thresholding of noisy pairs. Use the same lower limit code on r times the clean posterior statistic minus the treated one, then divide by two. Use .05/20 for simulation and separately for topic lower bounds across the ten arms and two families. Report both clean and treated TVs. Predict at least .05 combined mismatch, with both lower endpoints above zero in the full arm of each architecture. No comparison threshold on this sensitivity analysis. Retain the previous test of specificity, dose and capacity without substitution. In acute/ run python variation.py test and python variation.py H R with pinned tokenizers on the 31180ac streams after channel_stats.py. No additional inference.

## Blinded mathematical challenge and replay

A referee with no outcomes found no counterexample to the bounds under the stated assumptions but identified two important limits. First a topic bootstrap on a designed set has no population coverage guarantee. With iid topics scoring .10 with probability .9 and −.90 otherwise, the population mean is zero yet all twelve observations equal .10 with probability .9 to the twelfth power, about .2824. Every resampling quantile then equals .10. Keep the simulation and topic limits separate, and the 38 and 20 comparison families separate. Second, the stored trace validates probability and sampling intervals but does not uniquely identify the token. Substitution of an earlier special ID can reduce .531 bits to zero with the same saved intervals. Reproduce with python channel_replay.py test. Invalid IDs now fail but a change to a different valid ID requires replay.

In acute/ run python test_channel.py. Use mkdir -p /tmp/newchannelcheck then python channel_run.py g /tmp/newchannelcheck and cmp /tmp/channeltest/g.rowdose.txt /tmp/newchannelcheck/g.rowdose.txt against the original CPU smoke. Identical. For an independent repeat of the original 31180ac study run STUDY_MODEL=H bash remote.sh and R on this commit. Keep every original threshold, protocol, environment and seed. Independently count all CDF entries less than or equal to the random draw on the GPU, check the returned token against this count on every step, include all draws after the analysis cutoff. Require identical decompressed bytes and packages. Use gzip -n and the same filenames in outputs/channel_replay. Run python channel_replay.py H R. Report any disagreement. This is replication of computation, not a new sample. Same termination settings, $6 per new worker including contingency, $331.60 cumulative provision.

## Gemma measurements

Use STUDY_MODEL=H bash remote.sh at 31180ac in acute/ then python binary.py H, python bypass.py H, python variation.py H here. 255/384 pairs exceed .01 bit on the exact first-token test, 219 exceed .05. Mean first-token V .08825. At 16 tokens full V .04475, lower endpoints .00784 simulation and .02882 topic. This rejects the exact shared reassignment explanation under the sampling assumptions, but misses the specified .05 size. The sensitivity bound on combined TV mismatch is .01273 (simulation lower .00026, topic lower .00693), also below the size requirement. See outputs/channel/H.witness.csv, H.sensitivity.csv and H.variation.csv. Signs 52811 and Gaussian 52812 give V .10788 and .10775 respectively. Five of nine comparison arms pass the size and both interval checks on V. The effect is not specific to the full pulse. Identity of all sampled tokens awaits independent re-execution.

## Qwen measurements

At 31180ac in acute/ run STUDY_MODEL=R bash remote.sh, then python binary.py R, python bypass.py R and python variation.py R here. Exact first-token mean .08850 bit with 301/384 above .01 and 242 above .05. At 16 tokens V .12417 with lower endpoints .07015 simulation and .09655 topic. Both pass. Estimated combined TV mismatch lower bound .0424 (lower endpoints .02095 simulation, .03010 topic), missing .05. Six of nine controls pass the V size and interval checks, including the two sign draws with V .1182 and .1181. A departure from a single binary speaker reassignment is compatible with nonspecific changes to language. Independent replay pending.
