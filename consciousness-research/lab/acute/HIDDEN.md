# How many bits about the speaker do the labels miss?

**OPEN.** This follows the Gemma DIVERSITY estimates and the unfiltered results in CHANNEL. The point estimate of between-role variety in Gemma almost vanishes on the binary history label but has large simulation uncertainty. A small estimate cannot establish that speaker information is small. Ask a different, one-sided question. Can we certify speaker information in a message *in addition to* what a reader codes about it? Keep the original accounting and uncertainty. No new generation.

## A finite-sample lower bound

Fix a prompt pair, model and intervention. With S the balanced role, draw a message Y from its role-conditional distribution. Z is any fixed deterministic summary of Y. The role posterior p for an observed message equals (1+d)/2 in TWOSTORIES. The information still missing after the summary is

    I(S;Y | Z) = E[ h(E[p | Z]) − h(p) ]

in bits with binary entropy h. Draw three messages independently from the balanced mixture for that prompt. Partition them by identical Z. For each draw replace the inner conditional mean by the average posterior of the draws in its cell, **including itself**. Take the average over the triplet. Conditional on the three cell labels each cell mean has the correct expectation. Concavity of entropy shows that the expected statistic is a lower bound, even for rare cells. The statistic itself is in [0,1] by concavity. A singleton contributes zero. No estimate of a per-prompt rare conditional probability is needed. A high value requires messages that look alike in the recorded aspects yet give different evidence about speaker. A lower bound cannot measure the amount lost relative to clean, and a low value is inconclusive.

Compute this on the three 31180ac samples. First group by the **joint pair** of masked ADHU votes. This gives the two full labels to the observer. Requiring equality is stricter than grouping only by whether both votes are H. Also add the exact first generated token to the pair of labels. Use the complete censored 16-token response as the observation, exactly as in CHANNEL. Report estimates under coarser summaries and restrict the summands to H,H groups separately, retaining the denominator of three. The latter is a lower bound on their *unconditional contribution*. Use every comparison, including controls that failed earlier criteria. Do not infer that the same effect holds for every human reading or for full natural responses. The calculation assumes the recorded text classifications can be treated as fixed functions. Sensitivity to having one vote is descriptive.

## Predictions and checks

Under the full .38 change, aim for at least .05 bit **certified** beyond the two labels and .005 bit beyond both labels plus the first token, per family. Require the lower limits themselves to reach those numbers. Use BINARY on independent triplets in [0,1] and the same 12-topic resampling, both at .025/4. Report each separately. A difference in punctuation, response length, speaker name or the rest of the content could suffice. This is a statement about recoverability by an observer who knows the two generating laws, with no demonstration of internal access.

Separately audit the noisy DIVERSITY calculation. For binary h_i, subtract half of d_i d_j from its B summand for all prompts. This leaves its expectation fixed since d has mean zero and the two draws are independent. It gives .5(2h_i−1)d_i(2h_j−1)d_j with triplet range [−1/6,1/2]. Report the centered estimate alongside the original for all arms. Do not use this post hoc adjustment to pass the original gates.

## Limits of inference and a finite interpretation

In acute/ run python hidden.py test and python hidden.py H R with the pinned tokenizer. The enumeration covers every binary summary of four messages from disjoint speakers and 20 overlapping pairs, including contribution of just one class and the centered expression for B. A blinded referee verified the entropy argument given fixed pointwise classifications and independent triplets. Packet order, readers working across topics and resolving repeated strings once can introduce dependence. Even a valid lower limit under ideal pointwise ratings has no guaranteed coverage for new topics, judges or adaptive scoring.

There is a narrower interpretation with no rating-independence assumption. Fix the actual three messages, each with its two observed votes, for a known prompt and treatment. Draw one of their indices uniformly, and draw its role by the exact stored posterior. A listener sees the triplet including its codes, plus the summary of the selected message. The listener then receives the selected message itself. The information gained about the role at this last step is **exactly** the recorded statistic (identical messages have equal posterior). This finite experiment is conditional on the sampled set, not the full channel. It remains well defined if every rating was chosen after seeing the whole set. The paired assignments in TWOSTORIES are a different experiment.

### Gemma

Here on 31180ac sampled paths and d3e88ef ratings, the full pulse gives .3921 bit beyond the two votes, including .3158 from the jointly personal cell, and .0974 beyond both votes and the first ID. Under pointwise fixed ratings the simultaneous simulation and topic lower limits respectively are .3247 and .3439 for votes, .0597 and .0702 with the first ID. The two predictions pass on this model. Clean estimates are .3126 and .1278. These are lower estimates, not evidence of an increase in true conditional information. Centered B moves from .0752 to .0104. A direct comparison between the noisy estimate of B and the full-channel bits has no common units.
