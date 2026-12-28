# Independent likelihood score audit

I used revision `4720c0f` for the score attack only. Run `PAIRS=/tmp/atokens OMP_NUM_THREADS=2 /workspace/boundary-env/bin/python review/evidence/erase_ref.py`. No project imports or new results were used. The packet ordering and topic draw seed come from archival conventions.

The verifier recovers all 33 packets per family from the decoded original TRIAD answers, verifies packet and ballot digests, and selects 794 H and 193 R full triples in seed, draw, question order. It matches the unmarked and marked request lists and each complete decoded request from all 40,032 original REPORTING records. Direct assignments use exact oriented A/B logit sums with half for indistinguishable alternatives. Pooled and per-seed original assignments and adjusted gap endpoints reproduce, including controls.

Each tape likelihood becomes an integer in a common dyadic unit before differencing. The dynamic program minimizes retained evidence for each fragment with the choice to keep or spend one deletion, then adds the two minima. All 169 at-most-one combinations agree per pair. Baseline signs agree with floating likelihood totals. Synthetic tests check exhaustive subsets and residuals of either sign or zero at scale 2⁻⁷⁰. Topic resampling uses 100,000 writer-stratified draws and the .025/6 quantile with a positive denominator every time.

| Family | Self k=1 | Best direct | Lead | Three adjusted lower endpoints | Worst seed lead |
|---|---:|---:|---:|---|---:|
| H | .88035 | .73709 | .14326 | .18586, .13819, .10335 | .12774 |
| R | .38860 | .58290 | −.19430 | −.24068, −.26245, −.29840 | −.32000 |

H passes individually. R fails against every form on every seed, so the two-family requirement fails. Name accuracy falls to .50000 H and .28497 R. The single H baseline self tie becomes a loss because the adversary can selectively erase different terms on opposite sides. At k=12 it may retain negative evidence, unlike omitting all twelve prefix terms, which always ties.

These are bounds for independently chosen deletions per scored pair with access to the truth. The attack leaves later contexts intact. Success in H gives no guarantee about removal of a lexical cue from the input, and failure in R does not identify such a cue. A below-chance score under this adversary does not imply a blind observer would systematically invert the labels.

`/tmp/erase_ref.csv` contains 2,961 per-pair rows with twice-credit columns. `/tmp/erase_ref_curves.csv` gives all k=0 to 12 aggregate scores for both groups and both attacks. The CSV uses zero-based triple indices and pair order self/first, self/second, first/second.
