# Once the first word is fixed, does the rest still say who is speaking?

**OPEN.** The Gemma cross in WORD.md gives most of the change in a greedy history classification to the first choice. Could the apparent loss of speaker information in CHANNEL.md also be explained entirely by different initial wording? Comparing information increments after one token does not hold that token fixed. Each role has a different distribution of prefixes and a different posterior after observing its prefix.

## Intervention on the observation process

Use the same 31180ac channels as ORDER.md, scored on the same censored messages under both networks at 5bd32cb. No new calls to either model. Write r for either clean p or altered q, and s for either speaker. Split the first 16 generated tokens into x of length k and the remaining message y. Include the first terminating token and let the continuation thereafter be deterministically empty. For each prompt pair and alteration set

    w(x) = min{pS(x),pN(x),qS(x),qN(x)}.

This is the largest common subdistribution dominated by all four prefix distributions. Its mass O is the maximum probability that all four prefixes can be identical under one coupling. Any such coupling has diagonal mass at most w(x) for each x. To attain it, place w on the diagonal and couple the remaining normalized residuals independently. At least one residual is zero at each x. The case O=1 is immediate.

Choose a prefix with weight w, using the **same** prefix on all four branches. With probability 1−O send no message. Redraw a fair speaker independently of the prefix, then ask how many bits the subsequent text gives about this new speaker assignment. This is a distributional intervention. It is implemented by scoring each fixed sequence on the corresponding cache. There is no literal exchange of a hidden speaker variable.

    D(k) = sum_x w(x) [JS(pS(y|x),pN(y|x)) − JS(qS(y|x),qN(y|x))].

At k=0 this is the original difference in the information about the speaker. If changing the first k choices were the entire effect on each role's law, D(k) must be zero. A positive D(k) shows a loss on equal text that is not attributable solely to selecting different prefixes or changing role proportions. It does not say that speaker evidence is lost at every prefix. D(k) need not be monotone. An alteration of style or competence could change this quantity. Compare all sign, Gaussian and sparse draws separately. Each comparison has its own overlap support.

## Bounded estimation without a new experiment

For each original path use the mixture density m(x,y) = [pS(x,y)+pN(x,y)+qS(x,y)+qN(x,y)]/4. Half the paths were drawn from each network's equally weighted role mixture. For each network compute

    A_r = w(x) [rS(y|x)+rN(y|x)] / [2m(x,y)]
    h_r = binary entropy of rS(y|x) / [rS(y|x)+rN(y|x)].

Use B=(A_p+A_q)/2 for mass. Use T=A_p(1/2−h_p)−A_q(1/2−h_q) for information difference. Indeed each A has expectation O by summation. Thus the common subtraction of one half has expectation zero in the difference. Since w(x)≤r_s(x), A_p+A_q≤2 so B is in [0,1] and |T|≤B. This avoids exploding inverse probabilities on long strings. Conditional estimates can also be formed as mean T divided by mean B but keep the unnormalized difference primary. The latter gives little credit to large effects confined to rare common prefixes. At k=0 report the original paired simulation estimate too. Both are unbiased for the same difference but need not agree path by path. Weight all six paths equally, regardless of which model emitted them. Retain common random variates within each prompt variant.

## Predictions before the scores

At k=1 predict D>0 on the full pulse in both models. Require the point estimate to reach .025 bit and both fixed-bank simulation and topic lower limits above zero for a material loss on common initial text. For persistence beyond the opening use k=4 with the same rule. Also report k=0,2,8,15,16 descriptively. The empty-tail case must give zero. For each architecture and k=1,4 test full, nine comparison arms and full minus each comparison, 76 lower endpoints in all. For superiority require .025 bit advantage and positive lower limits over all six sign and Gaussian arms and disclose sparse results. No assumption that a larger effect on its own support is a larger effect under the same distribution. Use one observation per prompt variant averaging its six correlated contributions. Use the product bound of BINARY.md with level .025/76, halving differences of two Ts before inversion then doubling the limit. Report separate topic percentiles at .025/76 from the original CHANNEL draws. Include the arm's O estimate, raw estimates and conditional ratios. The two kinds of uncertainty are separate. No new selection or paid runs.

## Implementation and challenge

A masked mathematical reviewer checked the coupling, estimation weights, range and product bound. Two clarifications. Where w is zero define all contributions to be zero. A zero A contributes zero even when the corresponding entropy is undefined. The implementation requires finite log probabilities on every observed path, since our four laws all have unrestricted softmax support. Also equal weights are a sufficient way to preserve the pooled proposal distribution. Other weights with the same expected proposal could work. The unbiasedness statement concerns the pooled **unnormalized** estimate. Single pathways and ratios have no such guarantee. The interpretation is conditional on the fixed network's generation law. Shared unobserved causes of the opening and ending would prevent equating conditioning with intervening in a different system.

In acute/ run python overlap.py test g with the small ORDER test files in /tmp/ordertrial. The test enumerates all nine possible complete messages in each of 24 short examples with early termination. It compares directly summed JS and common mass with expectations of the path estimator, reverses the network axis, and includes a change that alters only the first choice. The small run tests data layout. With the 5bd32cb worker output run python overlap.py R H. The k=0 original column must recover the paired 31180ac clean-minus-altered information estimate, including for comparison arms where CHANNEL instead prints the difference from full.

### Gemma

On 31180ac messages scored at 5bd32cb run python overlap.py H then python assignment_check.py H here in acute/. All ten k=0 original estimates match the separate channel analyses to within 1e−12. With the full pulse the common-prefix weighted differences are .00852 bit after one token and .00337 after four. Common masses .33594 and .13876. Simulation lower limits −.04813 and −.05105. Neither difference reaches .025 or has both positive limits. The descriptive ratios to common mass (.02535 and .02432) are different quantities. Failure to establish persistence on the common part does not establish its absence.

### Qwen

Use R as for Gemma. All original k=0 estimates agree within 1e−12. At one and four tokens, respectively, .39076 and .26696 common mass, .04894 and .02794 weighted information losses with topic lower .03581 and .02180. Size and topic tests pass here, with simulation lower −.00631 and −.02634. No certified loss on these matched initial continuations. Preserve both failures.
