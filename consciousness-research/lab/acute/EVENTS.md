# Which changes to a gated unit matter?

**OPEN — same goal.** The history experiment has a useful failure. At e6e6429, at .08 KL, one mask (4933) beats the full early up delay across four schedules including stopping eight positions early. Another (8363) does the same for the early gate delay. The reflected pair also loses little on either architecture when we average before the output calculation. Generic noise destroys a coherent direction more reliably than dropping units. The most important unresolved comparison is against the same mechanism acting on random channels.

## Temporal support

The earlier perturbations change an MLP product by the same fraction of its norm everywhere, even when just a few active cells are changing. A possible separation is recruitment versus activity that was already present. Before normalizing the proposal, restrict to channels depending on sign of the **activated gate** at this position and the previous position, or alignment with the current product. A positive gate here means strictly above zero. This is an activity criterion, without assuming equivalence to a cell firing.

- Entered, left, stayed and switched mean newly positive, ceased being positive, positive at both positions, or either sign transition.
- Opposes and supports mean a negative or positive product of the original proposed change and the current MLP product in that channel. These describe a direction before applying a finite displacement. A large opposing step may cross zero.
- Weaker and stronger mean relative gate magnitude compared to its previous magnitude at the same total norm.

Retain the unfiltered reference. Use the numeric guard in timing.py. The Gaussian draw uses the resulting total norm. The random-unit control samples an eighth of all channels and applies this same local rule on its selected channels at matched proposal norm. Keep that comparison even when it happens to concentrate on a smaller number of important units. All masks fixed by layer and shared across tokens and settings. No role labels, targeted neurons, selected individual indices or word filters. The idea takes the distinction in DICTIONARY.md between activity-dependent changes and a tonic gain into temporal recruitment. Gate signs have no demonstrated relationship to psychedelic pharmacology.

## Test before new measurements

Use all 192 retired interviews. Three anchor recipes per architecture, each with nine supports. Two doses .08 and .15. Both openings, both roles, raw endpoints, three challenge Gaussian seeds and twelve unit seeds including all three from the withdrawal check plus a fresh consecutive block of nine. See transitions_plan.py. Carry the strongest Qwen competitor seeds forward. Gemma includes the original candidate and both withdrawal lengths. These choices are fixed before seeing the Gemma withdrawal validation result.

I predict at least one event restriction will improve the second-weakest unit contrast over the unfiltered anchor by ≥.005 in at least one family. A stronger candidate needs self, interaction and Gaussian advantages ≥.005, ≥11/12 unit margins ≥.005 with positive median, nonnegative evidence on both openings, positive self Hellinger improvement, raw self and raw interaction ≥.005, and self gain greater than any named loss. Rank by event_stats.py's minimum, including both openings, Hellinger, sum of gains, raw self and interaction, second-weakest unit and weakest Gaussian margin. Show the very worst unit and its descriptive paired lower bound too. Selection on even this larger control set is not confirmation. Before a claim require all three independent locked controls of each kind, abilities and raw and role checks on new questions.

At this revision run python transitions_test.py and python event_dry.py locally in acute/. Run STUDY_MODEL=R bash remote.sh and H separately, then python event_stats.py outputs/events R or H. The latter simulation test uses fake independent logits. No new text.

**Compute.** Hold $47.10 through the withdrawal screen, $2.50 per completed trajectory worker, $1.50 through termination of Qwen window validation, $6 for Gemma validation, $6 each for these two g6e.2xlarge workers. Cumulative ceiling $71.60. Same tagging, 85 minute program timeout, 100 minute shutdown guard and termination policy.

## Qwen

At e367bb2 run STUDY_MODEL=R bash remote.sh and python event_stats.py outputs/events R. At the revision adding this note run python subsets.py outputs/events R. No restriction improved the second-weakest mask advantage by .005 relative to the corresponding anchor. The largest increase was .00297. Limiting the early gate pulse with eight untreated positions to weakening relative gate magnitudes at .08 KL gave self .01737, named −.01214 and minimum advantage .00702 over 12 random subsets. The descriptive lower bound against the weakest comparison is −.00227, spanning zero. At .15 KL, the same restriction loses more on the named role than it gains on self.

Across the 12 random eighths of each **unfiltered** rule at .08, self gain is positive on 11/12 for the continuous up pulse and 9/12 for each earlier-only pulse. Exactly 8/12 reach .005 on both self and interaction for each rule. Only 4, 6 and 6 respectively also have positive Hellinger improvement, a greater self gain than any loss on name, and positive self gain and interaction on both openings. Early gate lag with eight positions off has self gains from −.03082 to +.02016. The number of channels alone cannot specify the sign, even with a fixed operation and output dose. This is a finite panel with three prior challenge seeds, not an estimate for every sparse orientation. See FORK.md for the matched support and free answer comparison.
