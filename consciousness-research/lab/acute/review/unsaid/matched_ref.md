# Blind check of matched sampling at 63dd918

The three-draw interval holds under the stated game. I read the design only. This checks neither the scorer nor any measured gap.

Condition on the selected game and all swap-invariant information. The last fair swap picks the world. For a query with laws P and Q, let S be tokens with P > Q and T those with P = Q. With independent fresh slot and tie coins, correctness in either world is

    [P(S) + Q(complement of S) + (Q(T) − P(T))/2] / 2 = (1 + TV)/2.

The tie correction vanishes. A fixed slot need not give equal conditional accuracy. Independent resets and coins give three independent votes conditional on the world, hence majority success 3p²−2p³. Separately, three draws from one slot have common mass at most affinity³. The resulting lower bound on optimal success uses the fair prior. Neither strategy requires drawing the greedy winner.

For each arm let t and h be the largest TV and largest squared Hellinger distance (1 minus affinity), possibly from different queries. At a common history, fix the policy's random coins. Both worlds take the same action, including the slot. Reversing the slot preserves both distances. Summing over children retains at least (1−t) times the common mass and (1−h) times the affinity of that node. Iterating gives the two terms in U3 via TV ≤ sqrt(1−affinity²). This allows adaptive actions even when posterior odds change.

Use the better attainable lower bound L and upper U separately per arm. Decrease both distances for L and increase both for U by 1e−8, clipping to [0,1]. For raw minus report, the interval is [Lraw−Ureport, Uraw−Lreport]. Average paired endpoints with the specified weights. Only a positive lower or negative upper endpoint establishes a strict sign. The exact one-step gap (t_raw−t_report)/2 can have the opposite sign.

Run `python review/unsaid/matched_ref.py` from acute/. All 4,410 synthetic comparisons passed with exact arithmetic. The check uses six three-outcome laws, including ties, identical and disjoint laws. It optimizes every history by recursion and compares against both bounds, including the adjusted versions. Both certified signs and both directions of sign reversal across horizons occurred. With laws (1,16,64)/81 and (9,36,36)/81 alone, adaptive slot choice achieves 818477/(2·81³) versus 807849/(2·81³) for the best fixed schedule.
