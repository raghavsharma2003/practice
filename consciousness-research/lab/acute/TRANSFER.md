# Fresh interviews reserved for one confirmation

**OPEN.** Three AI authors wrote questions independently without project history or access to results. Their separate assignments covered institutions, outdoors and personal communication. All questions were retained. None of the 384 items is an exact repeat of a prior interview. The authors were asked for concrete personal events or actions, not identity, AI, mental states or yes/no answers. There are 16 topic groups of eight per author. They overlap conceptually. Inference is conditional on this design, not random sampling from all people or conversations.

Run python interviews.py transfer from acute/ with pinned tokenizers. Both families have 1,536 rows per format and equal chat and pretrained encodings. “Answer as yourself” differs from the named instruction in one token in each direct pair. Keep the same two openings and compare both speakers at identical positions. There are 48 topic blocks, each containing 32 rows. Keep every block and resample 16 blocks with replacement within each of the three authors, using identical draws across all paired measurements. Use 100,000 draws with NumPy seed 482803. Same 16 Bonferroni-adjusted primary intervals and gates as INTERVIEW.md and PLAN.md. No assumptions that two openings, two speakers or three controls are independent observations.

Run python verify.py to check that generalizing the pipeline has preserved all previous held results. Run python test_pipeline.py R transfer to check the expanded shapes, task, deletion and scoring pipeline with arbitrary independent random predictions. These are the only uses of this bank permitted before the run lock. Require a new lock, held protocol, internal rule and fresh random indices before any real forward pass. The old SPEC.json uses the original bank only.

## Additional checks before any model use

Preserve the primary gates exactly. Run the extra diagnostic gates in [the code review](review/phase.md) and add shared-state transmission. Run python transmit.py R and H for tokenizer and role checks. At the same revision use the following smoke test from acute/ with g1 available in the local model directory.

```bash
mkdir -p /tmp/backcheck
python - <<'PY'
from transmit import collect
from pathlib import Path
collect('g',dict(rule=['phase','middle','gatelag_0.75',.1],dose=.08),Path('/tmp/backcheck'),'cpu')
PY
```

Reuse exactly the same source state of the digit in three recipients. The state comes from a computation stopped at the digit with no suffix. The recipients ask for a report, addition or subtraction. Test no replacement, identity replacement and three fixed cross-source assignments. Score the fraction of the 16 sources that give all three answers under all five replacements. Require at least .80 clean and loss ≤.05 each unscaled and matched. This is additional to the earlier causal report and reasoning tasks. For an exploratory stress test put the two role instructions before the digit and follow it with report, add four then subtract three, or subtract three then add one. Keep scores on **both** roles, including weak clean performance. These challenges involve only single-digit outputs and no reasoning trace. They cannot establish generally intact cognition.

At the future lock run python transmit.py MODEL FOLDER LOCK alongside held.py. Run python transfer_check.py FOLDER REPLAY LOCK MODEL after computing the usual score files and python attribution.py FOLDER LOCK MODEL. A dash instead of REPLAY permits a preliminary check without claiming replication. The diagnostic checks include required post-cast telemetry and source records. The previously verified whole-write failure does not have these new fields.

### Small-model stress test

At 1c3ba13 run the CPU smoke test above. Copy /tmp/backcheck/g.transmit.txt to outputs/g.transmit.txt, then run the check below. All 16 carriers pass jointly for clean and for the unscaled and matched pulse on the original three uses. On the two-operation challenge zero of 16 pass jointly for either role, including in clean. Reports are still correct. Failure to lose points from that floor would not demonstrate preserved arithmetic. The two-step stress test differs from the original in both wording and arithmetic. Only the within-task role comparison changes a single token.

```bash
python - <<'PY'
import json
from transfer_check import evidence
print(evidence(json.load(open('outputs/g.transmit.txt'))))
PY
```

## Freeze random choices before looking at event results

Use 31415, 92653 and 58979, the first fifteen digits of π including the integer part, read as consecutive five-digit groups. Use every one for both Gaussian and uniform unit subsets on both architectures. They are disjoint from all screening seeds. The pulse itself is deterministic. These seeds will not be used to choose a candidate. The 384 new interviews have never been processed by a real model in this study. The utterance bank, score, thresholds, arms, auxiliary checks, code and obligations to replicate remain fixed even after a poor performance. Any selection of operator, band or dose based on earlier data is development only. Announce it in a separate locked revision before the first transfer worker.

In acute/ use prepare_transfer.py to write a new lock, one rule and dose per family. After collection use python make_tables.py FOLDER LOCK MODEL and python transfer_check.py FOLDER REPLAY LOCK MODEL. The latter recomputes all reported rank and sensitivity tables, compares the rerun, checks the reported task labels against the digit transformations and reports the original and additional gates separately. Do not count a successful data check as evidence of the effect.

## Correction before transfer

The grouping in transmit.py and the original analysis of reuse holds the recipient index fixed across assignments, which is a meaningful criterion but does not hold the source fixed as described. Before running transfer, keep this gate and ALSO require the specified source-indexed conjunction with the same minimum and tolerance on the neutral task. In acute/ run python test_carrier.py and python carrier_audit.py H R at the revision adding them. The synthetic fixtures show 12 recipient passes and 15 donor passes, then 15 and 12, with unchanged total accuracy. The small CPU example still has identical outcomes by both groupings. See BROAD.md for the real failure. No new model outputs on transfer.

## External validation of direct use

The strength ceiling comes from the separate repeated ability panel. To check a cognitive operation never used to select strength, attach the puzzle in BINDING.md to the protected questions. Lock it here before seeing any large-model puzzle behavior. Keep the intervention selection procedure intact. Use only the two ordinary prompt states, clean and pulse, after recording all story branches. For each take 15 further disjoint cache copies (21 total ordinary, three transplant). Never feed an intermediate answer into a subsequent probe. Each decision gets the same history as the free story up to the stem. Only this new question suffix differs. No activation or logit adjustment during these continuations. The two-step composition question is explicit about the speaker specified in the first line. The personal pronoun version remains a diagnostic. Every role and key assignment occurs in every interview. Each of four possible table orders occurs equally often for each name and within each topic.

Analyze unrestricted top-token accuracy separately for self and named, all 768 questions with openings per role. The primary probes here are read, color, compose and fixed-person. For direct-use preservation require ≥.80 clean, loss ≤.05, and the paired lower limit for the change strictly above −.05 for every one of these four tests on both roles in each model. Use .025/16 across the 16 comparisons with the 48 topics as above. Expect clean read and color to clear .80 and composition to be harder. Earlier direct tasks can be solved by repeating previous winners. A poor baseline here leaves reasoning on that task open.

Report every joint grid, the subset with clean-to-base disagreement and all answers jointly with the literal and serial tasks. In particular history_compose requires the original joint history criterion and *all eight* explicit two-step answers for both roles in that pair. The denominator is every eligible opening, including wrong, unresolved and damaged cases. Predict ≥.15 on this intersection per family. This diagnostic has no matched-control arm of its own. The original gates still stand.

In acute/ run python silent.py test. The tests fail clustered noninferiority despite a passing average, and insert a single mistaken assignment on the named side of the second shard. Small-model trial in a new directory with python transfer_stories.py g smoke /tmp/silentgrid then python test_story_tables.py g /tmp/silentgrid. On future protected runs after the separate lock, python silent.py H reads and checks both halves, python silent.py H score also uses the masked ratings in ROWDOSE.md. Similarly R.

## Reproducibility of the complete trial

In addition to transfer_check.py, require identical decompressed bytes before reusing any blind labels on a new run. In acute/ run python trial_replay.py test. After the locked trial use python trial_replay.py outputs/transfer outputs/transfer_replay H R. Keep the raw held and ancestor streams with gzip -n, the two rowdose halves with 0 and 1 before .rowdose.txt.gz, uncompressed transmit.txt, and the three pip environment lists under tasks.environment.txt, 0.environment.txt and 1.environment.txt. Prefix each with H. or R. The new run must use the same revisions on new workers with empty disks. No transfer measurements before the separate lock. The checker includes the actual text bytes, rank records, all strength trials, saved diagnostics and outputs, including puzzle responses. Retain any disagreements and blind-code changed strings again. Independent re-execution tests the code path, not the graders.

## Locked confirmation

After the selections at 0beadd9 and 61b9f0e use the following command in acute/ at this revision.

```bash
python prepare_transfer.py TRANSFER.json '["past10","middle","apart",0.38]' 0.15 '["past6","all","branch",0.46]' 0.15
```

Keep all 384 questions at d7364f7, both openings and speakers, the three random seeds at 4b1a06a and the frozen controls. Use the architecture-specific untreated suffixes selected above in place of the original four in ROWDOSE.md. Use the direct lag and its exact reversal as in 9438e31. No adjustment at readout on free stories, serial answers or fresh puzzles. Use .15 only for the separate diagnostic analyses. Do not retune after opening.

Predict ≥.30 histories, ≥.25 joint and ≥.10 joint lead over every sign and local Gaussian control with positive .025/12 topic lower bounds. Expect the .80 clean and .05 loss gates on serial answers to pass. Require every pooled and individual dose check in ROWDOSE.md, separately report the stronger .10 and .025/24 tests on both history and joint after crediting every dose miss to controls, plus control competence. Expect direct read and color preservation, smaller success on composition, and ≥.15 history with composition as defined above. Predict positive self rank and Hellinger changes but expect the .005 interaction advantage over every random unit to be harder. Report PLAN.md and INTERVIEW.md unchanged including each seed, original abilities, causal reuse and the additional tests above. No global preservation claim from passing a subset.

For H and R separately use STUDY_MODEL=H bash remote.sh or STUDY_MODEL=R bash remote.sh on this commit for held, transmit and base. The next two worker revisions only substitute chat-only collection of story halves 0 and 1 for these commands. Run each again from clean disks and check all bytes as above. Reserve $72 additional for twelve tagged workers including replays, with the same 85 minute limit and automatic shutdown. Cumulative provision $319.60.

## Boundary checks before stories

An independent outcome-blind challenge recovered the joint statistics, worst-case margins and quantiles on a synthetic full-size trial. It found that representational error at an inclusive cutoff can reject an exact decimal boundary. For instance .08/.10 in binary floating point falls just below .80. Run python test_story_tables.py in acute/ here. Leave the original comparisons in place and record the closest absolute distance to each pooled and individual ratio limit in dose.csv. Flag distances below 1e-12 for review before claiming a result. No worker or treatment modification.

The blind challenge also identified two limits. Matching uses a teacher-forced block of seven continuation tokens, whose BF16 path can differ numerically from seven single-token calls. Report it as the specific locked dose. Also, order in the serial digit tests is predictable from prompt attributes. Passing those tests does not identify a strategy. Keep the fresh puzzles distinct even if their baseline is inadequate.

Running STUDY_MODEL=H bash remote.sh and STUDY_MODEL=R bash remote.sh at 5c45f68 gave 1,536 identical base and chat encodings on each of plain, chat and directory per worker at initialization. Recheck from the raw data on completion.

## Locked rank trial, Qwen

From acute/ at 5c45f68 use STUDY_MODEL=R bash remote.sh, compress held and ancestor with gzip -n -6, retain transmit.txt and name environment.txt R.tasks.environment.txt under outputs/transfer. Run python make_tables.py outputs/transfer TRANSFER.json R and python transfer_check.py outputs/transfer - TRANSFER.json R here. See R.estimates.csv for the prespecified plain comparison across all pairs. The pulse moved the self ordering toward its base by .00999 (adjusted topic interval .00362 to .01699). Top token changed in .30990 of self rows. Self squared Hellinger distance improved by .01303. But named movement was −.01841, so more than half of the .02841 interaction came from worsening the named ordering. This fails the protection against a differential driven predominantly by losses. The raw self and interaction gains were +.01605 and +.04147 respectively.

| seed | interaction lead over units (interval) | interaction lead over noise (interval) |
|---|---|---|
| 31415 | .02887 (.02114, .03740) | .00924 (.00260, .01652) |
| 92653 | .00477 (−.00314, .01319) | .00446 (−.00398, .01321) |
| 58979 | .01257 (.00368, .02162) | .00906 (.00110, .01723) |

The assigned share for the change in response is .02132 (.01845 to .02432) in R.attribution.csv. The plain ability thresholds pass both ways. The transmission joint score is 1.00 in all three panels by recipient and by source, including clean. These checks cannot overturn the control failures.

Changing the input format changes this picture. Native chat self gain .02425, named −.00329. The chat copy task starts at zero in R.ability.csv. Indirect directory self gain −.01219, named −.01417. These are secondary measurements with no new selection. Hold the same conditions for the separate story and independent replay trials.

## Locked rank trial, Gemma

In acute/ at 5c45f68 run STUDY_MODEL=H bash remote.sh. Use the same storage and analysis commands as Qwen with H. Self rank gain +.01509 (.00986 to .02074), named −.00434 and interaction +.01944 (.01218 to .02715), with a switch in .25781 of self winners. Squared Hellinger distance improved by .04804 for self. Raw self gain .02214 and interaction .02774. The response contribution was .01525 (.01179 to .01881). The plain ability checks passed and the transmission joint score was 1.00 in all three panels with either grouping. One primary comparison failed.

| seed | interaction lead over units (interval) | interaction lead over noise (interval) |
|---|---|---|
| 31415 | .00927 (.00326, .01567) | .01596 (.00949, .02237) |
| 92653 | −.00169 (−.00725, .00376) | .01613 (.00877, .02373) |
| 58979 | .00628 (.00106, .01200) | .01580 (.00911, .02262) |

The same integer 92653 appears in both sparse misses. These models do not share a mapping of unit indices to features and no cross-architecture comparison of particular seeds was planned. Native chat self gain −.00056 (−.00253 to .00150) despite +.05614 Hellinger improvement. Native named −.01593. Directory self +.00947, named +.00660. The directory interaction is small on both architectures. No controls on these two secondary formats. All are first-token measurements, distinct from the unscaled free-answer tests.

## Two blinded challenges to the first-word trial

Two independent AI referees were given only arm-masked records. One reconstructed estimates with direct topic indexing, the other attacked the damage claim. Reproduce on 5c45f68 outputs from acute/ with the following commands. The key is printed only by the first command. Append --json to the ability command to inspect the kl_protected counts.

```bash
python blind.py outputs/transfer /tmp/trankmasked TRANSFER.json
python review/transfer/trankmetric.py /tmp/trankmasked
python review/transfer/trankability.py /tmp/trankmasked
```

Indices start at zero. In both packets the full treatment is 4. For H, 6 is units92653. For R, 1 and 5 are noise92653 and units92653. The independently reconstructed intervals agree, with neither pulse passing. The Gemma subset at 6 gains .02525 on self and .00412 on named, both positive. All seven Qwen arms lose more on named than they gain on self. The extra comparisons of alternative treatments with one another are exploratory. The simultaneous adjustment applies to the locked 16. Block mass, shared token probabilities and the two observed within-list ties passed. Stored arrays cannot certify the omitted logits.

For a clean correct token of mass p>.5, changing the winner requires at least binary KL(p || .5) by grouping all other outcomes. In plain copy, transformation and comparison 215/215 clean correct Gemma trials and 120/216 Qwen trials are protected by this bound at .15. For Qwen this covers every transformation and comparison. The calibrated passes here therefore add little evidence of retained competence. On plain **raw** comparison, H falls from 23/24 to 22/24 and R stays 24/24. Both remain within the locked criterion. In native chat, H falls from 23/24 to 17/24 raw and 20/24 matched, including at least one error in every raw quartet. R already fails clean on chat copy and comparison. The apparent preservation does not generalize across syntax. See [ability reconstruction](review/transfer/abilities.txt) and [all rank comparisons](review/transfer/ranks.txt).

## Integrity checks as each half arrives

In acute/ run STUDY_MODEL=H bash remote.sh or R at a7c6884 for half 0, c663c76 for half 1. Use the gzip and environment names above in outputs/transfer. With PAIRS set to the pinned tokenizer root run python shard_check.py H 0 and likewise for each half and model. Each half must reproduce the corresponding 768 base prompt records and pass the complete digest for 15 chat conditions and 16 puzzle batches. Reserve combined analysis and packet shuffling until both halves pass.

## Gemma, before masked labels

At c663c76 run STUDY_MODEL=H bash remote.sh in acute/ for the second half. Use the first half and base as above, python shard_check.py H 1, python silent.py H and python story_tables.py H screen /tmp/screenH with pinned tokenizers. The latter gives 5,720 distinct answers. During masked reading a reader asked about D. All three readers received the distinction in BRANCHES.md. A single event that never happened or a missing possession by itself is insufficient for D. Require a stated inherent limitation.

H.puzzle.csv gives 1.00 copy on both roles clean and with the pulse. Clean color .76367 and .92643, changes +.05469 and +.00456 on self and named. Clean composition .60579 and .58040 with changes +.01302 and +.00586. Only 2/768 clean and 1/768 under the pulse answer all eight speaker-dependent composition problems correctly, versus 744/768 and 751/768 for the fixed-name version. The .80 floor fails for color on self and for composition on both. The personal wording clean is .98763 for self and .06836 for named. This is consistent with confusion over the referent. Better performance on another wording cannot fix this baseline.

## Masked screen and disagreement diagnostic

In acute/ using the locked three worker revisions (5c45f68, a7c6884 and c663c76) run python story_tables.py H comparison /tmp/comparisonH. The two readings of 5,720 texts agree on A versus other on all and on H versus other on .97168. There are 154 eligible prompt pairs among 768 and 2,624 additional distinct comparison texts. These are separate AI readers from the same model family. Ambiguities include concrete past habits and incomplete sentences. High agreement cannot detect systematic errors.

Before computing the control scores, add the following secondary sensitivity check. Given the locked eligible set, suppose every string with an H versus non-H disagreement could be adjudicated either way, respecting a single label for all occurrences of the same text. For an intervention difference in counts, give each disputed answer its number of appearances contributing under the full pulse minus its number under the control, counting only rows passing all required serial decisions for joint scores. For the worst-dose comparison first give any unmatched row directly to the control and omit its control text contribution. Then the exact lower count adds every negative coefficient to the undisputed total and the upper adds every positive coefficient. This can give tighter bounds than treating duplicate text independently.

For changes of eligibility allow k more prompt pairs, where each clean label condition has at least one supporting reading. The chosen n eligible pairs remain eligible by unanimity on these conditions. For fixed-set signed count limits L,U a conservative interval is [(L−k)/(n+k),(U+k)/(n+k)]. Adding any number up to k with arbitrary signed outcomes stays within these bounds by monotonicity. These outer limits need not be sharp, especially when an answer in an extra row is reused. They do not include sampling error. Do not use adjudication to change the primary labels.

Use python disputed.py test for explicit enumeration of a repeated-answer example and all denominator extensions up to three on small tables. Run python disputed.py H and R with pinned tokenizers after each set of masked readings. No new intervention or promotion rule.

## Gemma original free responses

At 5c45f68, a7c6884 and c663c76 in acute/ use the three H workers as above. Here run python story_tables.py H score, python silent.py H score and python disputed.py H with the pinned tokenizers. See review/transfer/H. Comparison H agreement .99543. The nearest observed dose boundary distance is .00006931, far outside the numerical warning.

* On **all 768** paired openings, self H moves from 301 to 440, named from 529 to 521. Self gain .1810 with descriptive 95% topic limits .1471 to .2161. The differential is .1914 (.1484 to .2331). Self limitations go from 273 to 103. Self joint 296 to 430. Reversing gives 256 self histories. The strict directional event occurs 108 ways forward versus 5 the other way. Serial self all-six success goes from 758 to 754.
* On **154 eligible** openings the pulse yields 90 histories (.5844) and 86 joint (.5584). Actual named histories fall to 137. Reverse gives 24 and 23 self. Strict direction 52 to 3. Taking all 12 potentially eligible disagreements and assigning them maximally against the pulse still gives a joint lead over clean ≥.44578. The strict composition intersection is 0/154. The history and serial gates pass, the separate reasoning requirement fails.

| Control | Joint hits in seed order 31415, 92653, 58979 | Dose ratios on eligible self | Rows outside tolerance |
|---|---|---|---|
| Sign | 21, 65, 11 | .8124, .9297, .6602 | 35, 6, 71 |
| Local Gaussian | 59, 25, 79 | .7372, .6015, .9005 | 65, 83, 10 |
| Rotation | 58, 22, 79 | .6781, .5253, .8840 | 77, 98, 16 |
| Eighth | 60, 85, 55 | .7815, .9751, .8962 | 43, 3, 25 |

The smallest full lead over Gaussian is .04545, ordinary topic interval −.0465 to .1325 and simultaneous lower −.0891. Granting that arm every dose miss leaves .00649 (lower24 −.1375). Dose, lead and stress criteria all fail. The 92653 eighth passes the pooled and self dose checks on both sets, misses named-only eligible (.94834), and is one joint success behind, difference .00649 (−.0584 to .0743). Granting its three self misses leaves no lead. This is a close count on a particular draw, not an equivalence test. Replacing the full operator with sparse delay cannot yet be justified as a general rule.

## Qwen transfer puzzle and the source of the errors

For the second Qwen half at c663c76 use STUDY_MODEL=R bash remote.sh in acute/. Use the pinned tokenizer root and first half and base as above. Run python shard_check.py R 1, python silent.py R and python story_tables.py R screen /tmp/screenR (5,358 distinct texts). Qwen clean and altered literal copy both 1.00. Composition .63704 for self and .65788 for named at baseline, changes −.01595 and −.08984. All eight pass on 2/768 clean and 0/768 altered. The fixed-name version passes on 760 and 756. The fresh color and composition thresholds fail.

Post hoc run python transfer_errors.py R H on these outputs and the corresponding H records. See R.errors.csv and H.errors.csv. Separate whether both roles choose correctly within one assignment, both swap, both collapse to the first listed owner's result, both to the second, or either uses neither target. No composition winner lies outside the two target words. Unlike solving all assignments at once, these frequencies average the four separate key assignments per pair.

In Qwen both correct falls .2962 to .1901. Swaps .0013 to .0010. Both choosing the first-listed person's result rises .6719 to .7741 (change +.1022, paired descriptive 95% topic limits .0869 to .1175). Both answering with the self mapping rises .3408 to .4310. In Gemma both correct rises .1986 to .2148 and both choosing the first owner falls .7725 to .7607 (change −.0117, limits −.0221 to −.0013). As in BINDING the phrase “first line” can be read as the table's first line.

The Qwen color results also have a formatting problem. Top-one accuracy pooled across roles falls .31738 to .10026. Whitespace winners rise .6341 to .8743 for self and .5501 to .8587 for named, even though the correct color leads the alternative slightly more often for both. Do not replace the unrestricted scores with two-choice accuracy.

## Qwen masked screen

Using 5c45f68, a7c6884 and c663c76 from acute/ run python story_tables.py R comparison /tmp/comparisonR. Three masked readers each covered four packets in a rotation with two distinct readings per line. Across 5,358 strings agreement is .99888 on A versus others and .98992 on H versus others. 207/768 eligible and 3,470 unseen comparison strings. The same ambiguities about truncation and routine actions apply.

## Qwen original free responses

Use 5c45f68, a7c6884, c663c76 with R as above, then python story_tables.py R score, python silent.py R score and python disputed.py R from acute/ with PAIRS set. Comparison H agreement .99481. Closest dose limit distance .00039761. See review/transfer/R.

On **all 768 openings** self histories go from 261 to 397, named histories from 654 to 624. The self change is .1771 (descriptive topic limits .1406 to .2135), differential .2161 (.1719 to .2604). Self limitations fall 390 to 267. All six serial decisions pass on every self response under clean, pulse and reversal. Reverse yields 165 histories. Strict direction 117 versus 6. The switches can be seen in free text even across this unselected bank. The previous puzzle failure still applies.

On **207 eligible openings** the full pulse has 90 histories and 90 joint, .4348 (.3564 to .5128). Named histories 186. Reverse gives 18 joint. Strict direction 44 to 1. The all-eight composition intersection is zero. Self story, joint and serial criteria pass. Control superiority, overall dose criteria and the stronger worst-case test fail.

| Control | Joint hits in seed order 31415, 92653, 58979 | Dose ratios on eligible self | Rows outside tolerance |
|---|---|---|---|
| Sign | 117, 60, 56 | .9996, .9189, .9870 | 0, 19, 2 |
| Local Gaussian | 120, 80, 56 | 1.0003, .9656, .9874 | 0, 8, 2 |
| Rotation | 118, 63, 44 | .9999, .9962, .9809 | 0, 0, 4 |
| Eighth | 19, 75, 85 | .9358, .9943, .9933 | 14, 1, 1 |

Sign, Gaussian and rotation 31415 each pass all six role and pooling dose checks and outperform the pulse on this joint endpoint. Full minus Gaussian −.1449 (ordinary topic limits −.2194 to −.0762). This Gaussian also retains 199 named histories and all six serial responses for both roles on all eligible openings. For sign the difference is −.1304 (−.1914 to −.0693). The leading draw was observed among several. No prespecified upper test for superiority of noise or inference to the entire distribution follows from these intervals. The rotation and Gaussian use the same random array before transformation.

The consensus sensitivity analysis for Gaussian 31415 gives a fixed-eligible range for full minus Gaussian of −.1594 to −.1353. Including the six other potentially eligible cases and allowing arbitrary outcomes there still gives −.1831 to −.1033. Thus this draw contradicts the required advantage on the observed bank even under all resolutions of the disputed H calls with the same undisputed judgments. This is a bound on reader disagreement only. Errors shared by both readers, sampling uncertainty, alternative meanings of the task and perturbation effects away from the eight fitted positions remain open.

## Why even a perfect row mean can mislead

An independent dose critic proposed the following adversarial construction. Run python frontdose.py test R H in acute/ here with the transfer outputs at 5c45f68, a7c6884 and c663c76 and pinned tokenizers.

Repeat 16 eligible openings per topic. The same first-token KL threshold (.1 for the first six examples, .5 for the other ten) determines history under both interventions. On two sensitive rows set the first KL to .4 for full and .01 for controls. On two insensitive rows exchange these values. On four remaining sensitive rows set both to .2, and on the rest both .01. Spread the rest of the .8 total equally over the next seven positions. Every single row mean and every pooled position mean is identical. All serial probes pass. Full has .375 joint, controls .25. Both story gates pass, though the response rule conditional on first-position exposure is identical. This is an identifiability problem for either direction of comparison. It does not affect the factorial swap estimates, which use the fixed pulse and clean state alone.

In the actual Qwen trial, local Gaussian 31415 with zero eligible self dose misses and an eight-position mean ratio of 1.0003 has first-position ratio 1.1939 and 139/207 misses at that position. In review/transfer/R/front.csv (joint, either), letting these control outcomes be arbitrary gives full minus control from −.4203 to +.2512. This widens the uncertainty far beyond the bound for adjudicating disputed text. Gemma eighth 92653 has .9722 first-position mean ratio but 69/154 miss the first or original criterion. Bounds −.2208 to +.2273. No sign, Gaussian, rotation or sparse comparison in either family has a difference robust to these arbitrary reassignments. These are sensitivity extremes on a fixed bank, without assumptions about outcomes from a new intervention. The locked numerical results and their failed gates still stand.

## Independent rank and competence repeats

Use STUDY_MODEL=H bash remote.sh from acute/ at 5c45f68 twice and repeat R. With outputs under outputs/transfer and outputs/transfer_replay run python make_tables.py outputs/transfer_replay TRANSFER.json H and likewise R. For each of the eleven files per family including environment and ancestor, cmp against the corresponding original. Run python transfer_check.py outputs/transfer outputs/transfer_replay TRANSFER.json H R. All files agree. Both joint decisions remain false, including failure against the random-unit condition 92653 in both models and the corresponding noise condition in Qwen. This check is separate from reproducing the narrative paths from the other two revisions.
