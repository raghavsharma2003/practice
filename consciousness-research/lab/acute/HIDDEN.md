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
