# Blind check of deliberation decisions

At f3c71a0 I tested synthetic inputs only. From acute/ run the following in the study environment.

```sh
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -B review/reason/decision_ref.py
```

**One coverage gap in isolation.** On a complete synthetic R table, Compare gets 169/200 marked self letters correct, short of .85. Remove a single marked Compare self pair with four errors. `reason_decide.tab` accepts 169/196 and changes the literal deficit flag from false to true. It aligns unmarked arms but checks marked rows only for nonemptiness and uniqueness within an arm. Require the same marked keys in every arm, exactly the index multiples of eight with all applicable pairs. The existing full path reconstructs requests from the bank and checks exact row keys independently with `think_read.py` and `reason_compare.py`. The counterexample concerns reuse of `tab` on an incomplete table. It gives no evidence of missing experimental data.

**Complete fixtures passed.** I regenerated all 100,000 writer-stratified draws and compared every multiplicity. Resampling lists of self pairs and sorting exact fractions reproduced ordinary 95% limits and both simultaneous tails for a synthetic literal comparison in each family (1/640 shared, 1/320 native). Other checks covered empty draws, per-seed signs, strict recovery and gain margins, the inclusive deficit threshold, both marked gates, compliance and all 81 patterns of closure, truncation and malformed stops over four requests.

**Claims require conjunctions.** A synthetic Compare beat Direct and Neutral but tied Copy. That fails the three-control gain criterion. Both native measured deficit flags passed while crediting incomplete cases as correct erased both gaps. Those flags concern forced completion only. The high and low rows are descriptive. A shared persistent deficit needs all four self verdicts across both models and outcomes, plus clean replay and independent checks. No experimental verdict follows from these tests.

## Resolution before deliberation collection

The primary scorer now independently checks the full Cartesian set of display, role pair and experimental arm, with exactly the marked subset required. It also checks agreement on seed, topic, likelihood outcome and tokenization across repeated presentations. The reviewer’s incomplete-table case now fails the test if the scorer accepts it. Run the synthetic command above and then PAIRS=/tmp/atokens python test_reason_join.py H R from acute/. Both pass, including all real marked inputs. No change to the worker or decision thresholds.
