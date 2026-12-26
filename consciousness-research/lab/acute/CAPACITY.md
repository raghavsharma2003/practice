# How much can we change before independent reporting fails?

**OPEN — set a ceiling on the same mechanism using no interviews.** The two drops in BROAD.md affect direct reports only. Those failures are unacceptable evidence for a global preservation claim. Determine whether a weaker version avoids them and whether they depend on perturbing the follow-up question itself. Use the same “past4”, layer band and delayed branch as before. No change to the failed result. No new transfer questions. The proposed ceiling is a development decision on previously tested abilities and still requires a new test on tasks never used to set it.

## Precommitted measurements

Run each positive strength in .10, .16, .22, .26, .30, .34, .38, .42, .46 with four untreated final positions. Test the 72 ordinary tasks and all source swaps in BROAD.md. For the three digit panels (neutral, self, named), take unrestricted decisions for reporting and for both calculations. Include every assignment, both indexings of the joint score and both positive and negative errors in the raw observations. No interpolation of strengths. Report ordinary physical responses as well as rescaling each decision to .15 and .08 KL from clean. Scaling here is an output diagnostic only. It has no effect on the physical strengths in the other tests.

Require every clean component ≥.80 and a loss ≤.05 in every component of every panel. This includes each of the three digit uses averaged over the five assignments, the whole 15-answer joint with recipient fixed and with source fixed, the nine ordinary component rates and the additional two-operation role tasks. With 16 perfect groups this tolerates zero newly failed groups. For each output dose consider only the initial uninterrupted sequence of increasing strengths passing both the raw and the scaled criteria. Prefer .15 if the sequence reaches at least .22. Otherwise try .08. The ceiling is the largest strength in that sequence. If neither qualifies, record failure. Passing a stronger isolated setting cannot erase an earlier failure.

Expect .38 to fail in both architectures, and at least .22 to qualify at one of the two output doses in both. Inspect *all* measurements even if no setting qualifies. Do not adjust an independent inference or threshold based on which stories look dramatic.

## Mechanism of the error

At the physical strength .38 keep the initial digit prompt, target and model fixed. Change “Which number was given?” to “Add zero to it. What is the result?” and independently change “The number is” to “The result is”. Both tasks have the very same correct answer. Test no intervention, the regular pulse, then the same change restricted either to positions through the digit or to positions strictly after it, keeping the final four positions untreated. Each digit row is paired across tasks. This diagnostic uses ordinary untransplanted digits and a joint batch of 64, distinct from the main grouping of 48. It can have different BF16 rounding. No claim of identity until checked. Expect the original report wording to reproduce at least two errors in the affected panel in each family. Predict fewer errors on adding zero with the same stem, and expect editing through the digit alone to reproduce at least half the original error count in at least one family. The split effects need not sum. Prompt wording changes token count and attention patterns as well as task requirements.

## Commands

In acute/ use python capacity_run.py H and R with pinned tokenizers. For local smoke use mkdir -p /tmp/captest then python capacity_run.py g /tmp/captest and python capacity_stats.py g /tmp/captest. Run python test_capacity.py for artificial broken sequences, donor and recipient distinctions and tolerance boundaries. Tagged GPU workers use STUDY_MODEL=H bash remote.sh and R. Archive with gzip -n in outputs/capacity. Run python capacity_stats.py H and R. Run after the unmodified 94f738d premise code on the same two workers with the same 85 minute timeout and 100 minute shutdown. Keep $145.60 including contingency. A timeout is a failed job, never permission to remove data.

## Recovery before any transfer

At a688315 the Gemma job completed the premise study and 34 capacity records but stopped on the base tokenizer check in model.inputs for the ordinary tasks. Check with gzip -dc outputs/capacity/H.incomplete.txt.gz | wc -l in acute/. Expect the same dependency failure in R. Keep all completed records. Use STUDY_MODEL=H bash remote.sh and R at the revision adding this section. Download both pinned checkpoints as for BROAD.md, with no change to the study or to the thresholds. Repeat the full capacity job from start and require identical prefix bytes for each existing partial file. Use python capacity_stats.py H and R on complete runs only. Reserve two additional tagged workers at $6 each, $181.60 cumulative provision. Same deadline and automatic termination. Analyze the independently complete premise study normally.

## Gemma

**OPEN.** Worker at 1728eba in acute/ with STUDY_MODEL=H bash remote.sh. Run python capacity_stats.py H and compare the decompressed original and replay prefixes below. The complete stream starts with all 216,921 earlier bytes. On ordinary tasks the worst raw component through .46 stays at or above .9167 (22/24), with losses no greater than 1/24. Yet direct reports in the named reuse task fall to 72/80 at .16 with only 12/16 joint recipient groups, 14/16 joint donor groups. Both candidate sequences end at .10. At .38 the named read score is 70/80 while both computations are 80/80. Although that readout recovers at .46, the self calculation score then falls to 75/80. No qualifying strength.

In the untransplanted diagnostic at .38 the named read with the original number stem loses three of 16, adding zero loses none. Restricting the intervention to positions up through the digit or only to later positions produces two errors each. These two restricted sets need not add. With the result stem, reading alone is already wrong on four in clean and seven on the pulse. Adding zero also gives no errors there. The result shows that differences in wording and operation matter. It does not locate the cause exclusively before or after the digit.

```bash
for m in H; do
  n=$(gzip -dc outputs/capacity/$m.incomplete.txt.gz | wc -c)
  cmp -n "$n" <(gzip -dc outputs/capacity/$m.incomplete.txt.gz) <(gzip -dc outputs/capacity/$m.capacity.txt.gz)
done
```

## Qwen

**OPEN.** Same instructions with R including the prefix comparison. All 130,217 bytes from the interrupted study recur. Raw scores clear the gates through .22. At .26, one failed neutral digit group out of 16 exceeds the .05 tolerance. At .38 there are 67/80 correct neutral reports versus 80/80 on both computations. Every raw failure in the entire sweep is in the neutral group. Both .15 and .08 output calibration already reduce neutral report accuracy to 60/80 at .10, with the calculations intact. Neither uninterrupted sequence begins. This excludes the four-position Qwen proposal even though the milder unscaled physical changes pass.

For the untransplanted diagnostic at .38, reading with the original number stem gives 16/16 clean, 13/16 throughout exposure, 16/16 with exposure only up to and including the source digit, and 12/16 with exposure strictly later. All errors are 1 on the description “first”. Adding zero gives 16/16 in all four conditions. With the result stem the same readout is 4/16 even clean. The wrong decisions there are all 1. The question changes error susceptibility, and intervening strictly after the source suffices to induce the failure here. There is no basis for claiming that the numerical information was erased at encoding.
