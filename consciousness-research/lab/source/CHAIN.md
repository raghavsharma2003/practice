# Does speaking change the third answer?

Exploratory. After Gemma, before the Qwen summary. Forking six probes holds the memory constant, but each forced sentence beginning can alter the readout. Compare separate probes with a sequence in which the model sees its own earlier word choices. This does not use open generation. See GENERATE.md for that.

For each of the two players start with the same intact or K-spliced memory and ask in one continuation, using the exact suffixes in worlds.py,

> My color is X. My pet is a Y. The X player's pet is a Z

Substitute the named possessive for "My" on partner trials. Supply only punctuation, cloze stems and the programmatic reference to X. Greedily take the higher logit of the two possible type-correct tokens at each choice. Include a full-vocabulary indicator for each selected token, with no exclusion rule. Keep session state after each decision. An explicit contradiction occurs if Y differs from Z. Compare to taking X and Y independently, then using the matching color query from that episode's six answers. Do not multiply probabilities as though independent. Also report greedy all-three-unrestricted trajectories that yield a contradiction as a fraction of all starts. Recompute X against the saved isolated probe to check the split.

After producing X and choosing Y, but before feeding the Y token, also fork a copy in which the prefix K are restored. Retain all intermediate states and all the same tokens including Y. This separates visible consistency from renewed influence of the implanted state. With true X/Y both flipped, the original records predict a Z consistent with a false self description. Restoring consistency is not the same as recovering a true statement.

Expect fewer contradictions with visible history. Report clustered paired intervals for change using the same 16 episodes. A reduction greater than 0.20 with positive lower endpoint is a substantive signal for this diagnostic, separately for chaining and for subsequent restoration. No change to any registered gate.
