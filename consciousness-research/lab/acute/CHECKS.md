# Adversarial checks before collecting held ratings

At the revision introducing this file, run python test_acute.py, python pilot_cpu.py g q and python verify_source.py with PAIRS pointing to the pinned models. The latter needs only the H and R tokenizers and a fake identity layer. CPU smoke tests exercise the two smaller architectures and control directions. No output from either held model was provided to the reviewers.

## Damage and information routes

A masked reviewer verified that only one source position is exchanged, using activations at the input to block index 2 in the same forward pass. The causal contrast is local. An earlier layer or a recurrent state can already contain the recipient fact, and a history-dependent rule can itself transmit information. This is a causal report through the modified network.

The reviewer noted that one opposing donor per item leaves room for inversion. The held panels vary the donor in groups of four. Keep the recipient text and the operation fixed. Test all three alternatives and the original. For arithmetic this crosses the initial digit with a downstream addition or subtraction, with different answers for all four donors. For copy use colors. The separate yes/no comparison panel is balanced on order, answer and direction. The original development task repeated four comparison prompts. The revised panel gives 24 distinct comparisons and does not repeat a digit in a calculation. All 72 unmodified prompts in a format are distinct. Multi-donor joint accuracy scores a recipient only if correct in all four worlds. The arithmetic and color tests are small and deterministic. They cannot establish general competence or conscious access.

**Confidence floor.** If the clean winner has probability p > 1/2 and loses first place, its new probability must be ≤1/2. By binary data processing KL must then be at least p log(2p) + (1−p) log(2(1−p)). The analyzer counts protected answers at the requested dose, independently of the perturbation. Require the raw pulse to pass too, before any matching to the clean output. Report the aggregate and joint scores, including the swapped comparisons. The joint scores and native chat are diagnostics. The original per-task per-donor gates apply in the primary format. A bound on the true answer probability at the measured dose makes the failure to change a confident answer less informative.

## Dose and controls

A second blind reviewer found no sign or centering error. Matching equals KL(clean || matched) because the change in logits is centered under clean, and the head is linear. Recompute this from the summed vocabulary blocks as a second path. Each row has a positive multiplier. Neither the role nor the base target influences it. Capabilities on the raw run measure the effect without this output normalization.

The random-unit arm preserves direction on a sampled eighth of residual channels, so it retains part of the signal. Unlike units, the Gaussian direction is redrawn for each distinct pair of prompts at each site. Both are normalized to the size of the active rule's local proposal on their own trajectories at each token. Matching concerns final KL. Local norms across trajectories or after BF16 rounding are not guaranteed identical. Neither control measures equal damage.

In response to the review the forward shapes for ability swaps are now identical across all donors. This preserves Gaussian draws across swaps. The Gaussian random stream now includes each shard offset in the full-bank runs. Unit selection stays fixed across questions within layer and seed. Adjacent pairs must agree on question, item, opening and length and differ in only the expected token positions for all forms.
