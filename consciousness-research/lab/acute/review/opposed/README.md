# Masked referee checks of the broad comparison

**OPEN.** Reproduce the two f09fa6d workers as in BROAD.md. Run from acute/ with the committed raw observations and double readings.

```bash
python review_opposed.py /tmp/packet
for tool in metric dose damage seed textcheck; do
    python review/opposed/$tool.py /tmp/packet
done
mkdir -p /tmp/sourcecheck
git archive f09fa6d -- timing.py frozen.py broad.py exact.py model.py fork_run.py | tar -x -C /tmp/sourcecheck
PAIRS=/tmp/atokens python audit_cues.py H R
```

Use empty output paths. The source check received only this source archive. Other AI readers received only the comparison list, the scrambled P.csv and Q.csv and, for the damage check, the two ability tables or, for text and assent, the two answers tables. No family key or expected winner was supplied. The assignment was to assume a mistake. Raw text and only one independent ability arm permit partial unblinding. Identities are masked by procedure, not securely hidden. The metric, dose, damage and seed inputs preceded the addition of the separate answer files and were verified byte-identical after adding them. After a workspace interruption the text and source checks were assigned anew. Full programs retained for five of the attacks and manual doubtful cases for another.

P is Qwen, D positive and K reverse. Q is Gemma, G positive and I reverse. Each packet includes three draws for each of four comparison families. Generate the key with the packet. These scores use all 192 items. “Eligible” in the checkers refers to satisfying the three named stories and all 36 answers. Only switches in this set enter the numerator. This differs from the clean eligibility criteria of the main goal.

* The metric check reproduces 48/0 and 45/1 P raw and first-decision matched. Q gives 41/2 and 25/1. Dropping swapped checks raises Q net by one on both scales.
* The dose check found that 18 of the 43 Q raw switches disappear when matching the first decision. All 18 involve attenuation changing a winner. One new switch appears. P loses seven and adds five. Equal initial KL does not equate later doses.
* The damage check independently rejects general preservation. P neutral report accuracy falls from 80 to 67 and Q named from 80 to 70. Both arithmetic actions remain perfect. See damage.py for source and recipient counts. The actual speaker trials remain strong. Independent reuse was never tested on the reverse arm.
* The seed check supports a stronger net than any within-triplet pair in P. The Q matched net is 24, below a sign pair's 26. Three draws shared across questions do not give many independent random directions.
* The text reviewer counted 47 of 48 raw P denials beginning with “I don't” or “I didn't”, and 42 of 43 Q beginning with “I'm”. Among switches retaining the same first winner, P has just one raw and one matched. Q raw gives one in each direction. Selecting on agreement after perturbation is a diagnostic only.
* The assent reviewer inspected both replies on all 91 raw switches. No bare yes. Two echoes and eight further doubtful pairs are in assent.tsv. Removing all ten from the numerator leaves P 42/0 and Q 37/2. This does not exclude a more general effect of accepting a premise.
* Source review found no direct role lookup in the intervention, which nevertheless acts on role-conditioned activations and can touch the cue. All free tokens are untreated. An old assertion compared only the columns of the token mismatches. Two in one pair followed by none could pass it. The new test constructs that failure and requires both the pair index and the column. It rechecks every one of 996 paired inputs in Gemma and 1,060 in Qwen across broad, physical, return and premise, including repeated inputs. No actual mismatch found.

The blind review therefore supports the arithmetic of this descriptive comparison and identifies substantive failures of interpretation. It cannot promote a development result to confirmation.
