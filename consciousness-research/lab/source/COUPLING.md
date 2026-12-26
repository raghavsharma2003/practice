# Three individual answers that cannot all describe a function

Post hoc, after both primary results. A simpler interpretation does not need bijective assignments. In a record indexed by i, write j for the other player. Let F map player to color, H player to pet and G color to pet. Among six independent prompts, take exactly these three events.

1. The model gives player i the color of j.
2. It gives player i the pet of j.
3. It gives the color of j the pet of i.

If they all hold, H(i) differs from G(F(i)). This only requires that an answer describes a single-valued composition. It does not require invertibility. Multiple pets of one color, ambiguity in "My", or different interpretations of the question may violate that premise.

Use the three **full vocabulary** token probabilities u, v and w. In every coupling of the individual answer distributions the three events coincide with probability at least max(0, u+v+w−2), by the union bound on their complements. This is sharp for that particular conjunction. On a unit circle place the three complement intervals consecutively, wrapping around if needed. Their union has length min(1,3−u−v−w). Draw the actual token conditionally in each event or complement to reproduce its marginal. This is a lower bound on contradictions, not a formula for all possible inconsistencies.

The two triples are a partition of the six probes. Let L0 and L1 denote the two lower bounds in an episode. The minimum probability of at least one of these specific contradictions is max(L0,L1). For both at once it is max(0,L0+L1−1). These bounds are attainable separately by coupling the two blocks with nested or minimally overlapping events and using their conditional distributions. Across episodes take the mean after applying each bound. A common faithful table even with off-pair omissions has u+v+w≤2 for either person, hence the pooled ceiling. No latent-variable prior or independence of sampled answers is needed for the coupling statement.

These are restrictions on hypothetical joint samples with the **same marginals** as separately prompted answers. Chaining one answer into the next changes the marginals. The bound need not apply to a dialogue. Report episode-wise bounds and bootstrap over episodes as before. The split by player is exploratory.
