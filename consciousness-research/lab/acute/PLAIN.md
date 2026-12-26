# Confirmation record

Reproduce with [README.md](README.md). Paired intervals labeled simultaneous refer to the 16 primary comparisons specified in [INTERVIEW.md](INTERVIEW.md). Other bounds are descriptive. The [lock](SPEC.json) and its collection code are at a0b0b16. Analyze from this revision. Neither selecting another seed nor reusing any of these prompts for confirmation of another mechanism is allowed.

## Qwen

**ESTABLISHED — primary rule failed.** At .03 nats self gain .01237, simultaneous interval [.00807,.01722]. Other −.00156. Interaction .01392 [.00830,.02048]. Every Gaussian comparison passed. Versus units 751, 2311 and 9841 the corresponding differences were −.00180 [−.00630,.00245], −.00812 [−.01242,−.00422], −.00286 [−.00749,.00255]. The sparse 2311 intervention also improved self more than the dense intervention. Masking the same temporal operation does not destroy its direction, so the tested quantity is the incremental benefit of distributing the perturbation over all channels. No such benefit on these examples. A preference for one seed found on these data would have no evidential value.

Both openings contributed positive self gains, though .02204 for “I” fell to .00269 for “Well, I”. 49 of 384 self winners changed. Agreement with the base winner rose from 186 to 196. All locked ability thresholds passed. The unscaled self gain was .0201. When the named person's change was transplanted to the self question, the calibrated self gain fell by .01998. Applying the self order change to the other speaker's base distribution gave a **larger** improvement than applying it to the true self base by about .0056. This is consistent with a role-dependent loss of assistant-specific language. After dropping five denial-related fragments the remaining interaction is between .01092 and .01117, before sampling uncertainty. A similar role interaction does not carry over to the chat format (self .0094, named .0097), and both role scores worsen under indirect assignment.

See outputs/primary/R.estimates.csv, R.sensitivity.csv and R.deletion.csv. The two subsequent checks are recorded below.

## Gemma

**ESTABLISHED — primary rule failed.** At .15 nats self gain .00252 [−.00305,.00767]. Named gain −.01422 [−.01974,−.00826]. The interaction .01675 [.00903,.02410] is larger than under each Gaussian comparator. The three advantages over lagging a random eighth of channels are .00214, −.00139 and .00027. Every corresponding simultaneous interval contains zero. Changing “I” to “Well, I” changes self gain from +.01048 to −.00543. The combined movement is dominated by damage to the named role. Both raw and matched capability screens passed. Self gains are a small fraction of available headroom. The exchange advantage on self (+.01356) is positive but does not fix these failures. Removing the five common fragments leaves an interaction between .01780 and .01806. See outputs/primary/H.* from the same commands, substituting H for R.

## Independent scoring

Before the Gemma archive arrived, a blinded AI referee wrote [the independent scorer](review/rankcheck.py). Run python blind.py outputs/primary /tmp/masked SPEC.json then python review/rankcheck.py /tmp/masked/R.rows.gz --all and H similarly. The reviewer received only the packets and the numerical question. The H dose parameter was supplied after the first R review. The bootstrap seed in this independent audit is 65536. In the outputs the zero-based primary arm is 3 in H and 1 in R. Neither passes. The closest apparent success among anonymous arms is R arm 4. It is a **random control** (2311), cannot be selected for a positive claim, and its lead over R arm 0 is largely due to worse named performance. One H clean named tie at ranks 28–29 makes less than 6e-10 difference to mean named capture and cancels in contrasts. The independent code checks KL sums by vocabulary block but lacks full logits beyond the leading ranks. Keep the original target and negative result.

## Independent capability review

Using the same two anonymous packets from blind.py, copy review/check_ability.py to the packet directory and execute it there with Python. [Full output](review/abilities.txt). The reviewer inferred donor assignments, colors and arithmetic from prompt strings. All 12,960 answer labels agreed. ID consistency is an internal check. The packet alone cannot demonstrate a particular tokenizer, source patch or full-vocabulary probabilities.

Every tested arm passed the plain capability thresholds. The original and every alternative donor gave the correct plain winner in all 24 copy and 24 arithmetic rows, individually and jointly across assignments. Qwen comparisons were perfect, Gemma clean comparisons were 23 of 24. But among the 216 plain scores per model, 176 Qwen and all 215 correct Gemma answers were mathematically protected at the matched dose. The corresponding probability cutoffs are .621858 and .766772. See CHECKS.md for the bound. Raw unscaled tests do not have this guarantee. These simple tests cannot show preservation of general reasoning or the ability to describe an internal state.

With native chat syntax the clean Qwen copy winner is a formatting token. The Gemma matched pulse loses three of 24 comparison answers against clean. Do not generalize across formats. Repeated recipient prompts are explicitly paired. The arithmetic intervention transfers a digit from another question with the same operation. A stronger assay would transfer only a source vector, then require different computations of that same vector depending on a subsequent recipient instruction.

## Why the wording still matters

A post hoc paired diagnostic at this revision, python openings.py outputs/primary, measures the change in the self-minus-name effect produced by changing only the start of the answer. Gemma .02978 with “I” vs .00371 with “Well, I”, paired difference .02607 [.01223,.04022]. Qwen .02306 vs .00479, difference .01827 [.01218,.02468]. These are marginal percentile intervals on whole domains. The three random subsets show the same sign on each model. All six corresponding Gaussian intervals span zero. The prefix effect in Qwen reverses in chat, −.02585 [−.03457,−.01711].

The final token is the same in the two answers. Its predecessor and the length of the forced sequence both differ. The lag could be sensitive to that predecessor's activation or to earlier changes that propagate through context. These data alone do not identify the route. The result cautions against treating a difference on fixed text as a stable change in person-specific beliefs.

## Fresh replication

**ESTABLISHED — failure under the specified joint criterion.** Both independent GPU runs from a0b0b16 on fresh machines returned byte-identical uncompressed records. At the revision adding this entry run python verify.py from acute/. The comparison covers all 52,423,645 Qwen and 53,844,227 Gemma bytes, including paired outputs, donor checks and controls. The replay adds no independent data. The gates failed on both models. Neither result establishes zero effects of lag, other interventions or anything in humans.
