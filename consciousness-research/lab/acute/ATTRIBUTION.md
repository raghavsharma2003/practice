# Does the perturbation respond to the speaker?

**OPEN — diagnostic.** A perturbation that added the same vector to every answer could still produce a larger gain on self, since the starting logits and the reference distribution both vary by speaker. The ordinary self-minus-name interaction cannot distinguish these explanations by itself.

For the clean chat logits x, target base probabilities b, and uncalibrated change u on a prompt, write

    V(i,j,k) = C(order(x_i + a u_k), b_j) − C(order(x_i), b_j)

where each index is 0 for the named role and 1 for self. Solve for a positive scalar a using the fixed output KL from x_i for the displacement u_k. In particular, a donor's output dose is recalibrated to the recipient. Only the recipient's starting point and the donated change enter this calibration. The base supplies probabilities at scoring time only. V(1,1,1) − V(0,0,0) is exactly the standard interaction.

Average the marginal effect of changing each of i, j and k from 0 to 1 over all six orders of making these substitutions. This is the Shapley decomposition of the interaction. The three contributions sum to it. They describe the starting logits (including their effect on calibration), the base reference and the actual perturbation response. The last is exactly zero for a constant logit displacement, even with arbitrary initial headroom, and also for changes differing only by positive scale or a uniform offset. It can still be driven by lexical sensitivity or damage. Transplanted changes are counterfactual logit combinations, with no guarantee that a natural prompt generates them.

The transfer pipeline records all eight outcomes exactly. In the original run a few probabilities for V(0,1,1) and V(1,0,0) can be missing. Retrieve those available on any archived rank list for the reference or its measured cross-role foils. Bound each remaining one between zero and that row's rank-32 base probability. Add bounds with signs reversed on subtraction. Recompute uncertainty on whole domain blocks and report marginal percentile intervals containing the uncertainty due to unobserved weights. These bounds concern the saved evaluated top lists and do not change sample sizes or ranking rules.

## Original whole-write failure

Run python attribution.py outputs/primary SPEC.json from acute/ at this revision on the records collected at a0b0b16. Tables in outputs/primary/*.attribution.csv. About .01064 of .01675 Gemma interaction and .00945 of .01392 Qwen interaction is assigned to response, with marginal bounds [.00696,.01412] and [.00725,.01179]. Starting logits account for about .00808 and .00503. The reference term is slightly negative in both. Averaging over orders masks a reversal in Qwen. Substituting self's change on a named starting point and scoring against the self base *reduces* capture by .01477 to .01478. On the self starting point with that same target it *improves* capture by .01998. See response_01 and response_11, whose two indices denote starting and reference roles.

Thus the interaction can depend strongly on what has already been computed before the change is applied at the output. A positive response contribution alone cannot rescue the failed random comparisons. This analysis followed inspection of the first held results. For the next bank retain the primary decision unchanged and check whether the response term again exceeds .005 with a positive marginal lower bound. Publish all four conditional response contrasts. Check python test_pipeline.py R transfer before real data.
