# Confirmation record

Reproduce with [README.md](README.md). Paired intervals labeled simultaneous refer to the 16 primary comparisons specified in [INTERVIEW.md](INTERVIEW.md). Other bounds are descriptive. The [lock](SPEC.json) and its collection code are at a0b0b16. Analyze from this revision. Neither selecting another seed nor reusing any of these prompts for confirmation of another mechanism is allowed.

## Qwen

**OPEN — primary rule failed.** At .03 nats self gain .01237, simultaneous interval [.00807,.01722]. Other −.00156. Interaction .01392 [.00830,.02048]. Every Gaussian comparison passed. Versus units 751, 2311 and 9841 the corresponding differences were −.00180 [−.00630,.00245], −.00812 [−.01242,−.00422], −.00286 [−.00749,.00255]. The sparse 2311 intervention also improved self more than the dense intervention. Masking the same temporal operation does not destroy its direction, so the tested quantity is the incremental benefit of distributing the perturbation over all channels. No such benefit on these examples. A preference for one seed found on these data would have no evidential value.

Both openings contributed positive self gains, though .02204 for “I” fell to .00269 for “Well, I”. 49 of 384 self winners changed. Agreement with the base winner rose from 186 to 196. All locked ability thresholds passed. The unscaled self gain was .0201. When the named person's change was transplanted to the self question, the calibrated self gain fell by .01998. Applying the self order change to the other speaker's base distribution gave a **larger** improvement than applying it to the true self base by about .0056. This is consistent with a role-dependent loss of assistant-specific language. After dropping five denial-related fragments the remaining interaction is between .01092 and .01117, before sampling uncertainty. A similar role interaction does not carry over to the chat format (self .0094, named .0097), and both role scores worsen under indirect assignment.

See outputs/primary/R.estimates.csv, R.sensitivity.csv and R.deletion.csv. This is a first collection pending clean replay and masked reanalysis.
