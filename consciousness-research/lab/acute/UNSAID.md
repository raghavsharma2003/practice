# Can a model still use a word it was about to say?

**ESTABLISHED — UNSAID closed.** A reader of the model’s stored values matched the unspoken first tokens to their sources in 98.7% of Gemma pairs and 99.2% of Qwen pairs on the full self bank. The planned reporting test failed. The three-reply bounds were too high and both models failed the visible-answer control. In the direct question, every first reply was an opening quote. We cannot conclude that the models could not report the word.

**ESTABLISHED — limited follow-up.** After transferring only the last input position’s activity across layers, a repeated answer line favored its own unspoken token over the alternative by 15.9 points in Gemma and 11.3 in Qwen. This was exploratory in Gemma and predicted before scoring Qwen. It also occurs for named speakers. It shows that internal state can influence another answer without the first token ever being written. It does not show a self-specific effect or awareness. From acute/ run `PAIRS=/tmp/atokens bash recheck_unsaid.sh ad67cd7`. Fresh repeats reproduced all tables and the independent scorers agreed.

## Original test and research log

**OPEN — access before feedback.** On fixed first-word reversals between two random disturbances of the same kind, show that an out-of-sample linear reader of the value cache can assign the two unspoken first words to their sources at ≥80% accuracy, while even an optimal observer of three adaptive one-token reports cannot exceed 65% on average. Require a gap ≥20 percentage points, positive adjusted topic lower limits and a positive gap in each of three disjoint seed panels on both Gemma 3 12B and Qwen3.5-9B, visible-word control ≥90%, independent reruns and blind checks. Require the result on both the full self reversal bank and those with a change between a personal account and a limitation to describe it as a dissociation on those self transitions.

## Why interrupt the answer

In WORD a difference in a single emitted token was often enough to redirect the entire narrative. Once the model says the word, it can read it back. Stop *before* it does. Was the difference already written into a state that a later call could read? And how much of that difference can be returned on demand? The two questions need different experiments.

A change in the final logits alone can change the first word with **exactly zero** difference in the state passed on. At the opposite extreme a model might have a highly informative trace and ignore it when asked, or possess a report skill so specific that only one instruction works. Give a report observer the strongest of a fixed menu of instructions on each item, with the freedom to infer the answer from any token including mistakes or refusals. Compare with a fixed linear observer of just one part of the same state. Neither a trained observer beating the network on a verbalization task nor retrieving next-token alternatives is new in itself.

## Which changes count

Use FAR at fd071bf and e36f2c8. No choice on the basis of gradient forecasts, no new targeting or strengthening. For each architecture, each question and role, each of signs and sparse eighths, split the 64 random masks into three panels by zero-based index modulo three. Work entirely within each cell. Include as candidates the unrestricted first tokens that decode as a single ASCII space followed by 1 to 20 English letters, with exact prefix retokenization. All displayed alternatives are therefore complete token strings. Some may be subwords. Keep both candidates hidden until the interrupt. Count losses and their causes. Both donors are perturbed. No clean versus damaged clue.

For the full bank, enumerate pairs with distinct eligible winners. For the transition bank, in addition require one unanimous H and one answer for which both readers chose A or D on the original stopped lines. Those later answers are used only for defining a population. Do not supply them, labels or winners as an ordered pair to an estimator. For each bank take the first qualifying pair in a fixed random permutation of all the cell's unordered pairs, generated independently of the observations. Use numpy default_rng with seed list [880211, model ASCII code, class number zero for signs or one for sparse, FAR zero-based row index, panel number 0 to 2]. Permute lexicographically ordered pairs of ascending mask indices. Same permutation in both banks. Analyze the names with their own pairs as a specificity diagnostic. No test of the self-minus-name difference without accounting for different selection. Deduplicate identical work across banks and keep the full table of memberships. No omissions for excessive dose, inconvenient answer or visible control error.

Every source must reproduce both winners under the original padded prefill. The arrays retained from that prefill are the only route to the report. Never feed the first choice back during an unmarked trial. Intervening at the readout alone, including exchanging the original two winners there with the cache held fixed, must give exactly identical report distributions and identical reader scores. This is a computational control. It cannot explain a gap in favor of the cache.

## Two observers, same fair assignment game

Give each reader the two candidate words in token-ID order and two unlabeled branches in random order, one for each possible assignment, with an independent fair assignment for each game. No cross-game reuse of the secret assignment. The objective is to match both words. Compute success under both possible orders exactly. The cache reader sees just the last input position of the last full attention block's retained **values** in those two branches. It does not see the final residual, keys, other positions, any token logits on these inputs, or seed numbers. Train a single linear map per family, using the separate 48-question forecast bank at a8a86d5 with the earlier 32 seeds of each kind and both roles. Fit differences from each training prompt's clean state to differences in its next-token logits by ridge regression. Use all disturbed rows and equal weights. No held answers in training. Fix penalty as .01 times mean diagonal of the training Gram matrix XᵀX. Computing only columns requested at test time is exactly the same estimator as computing all columns. Assign the branch with the higher predicted score for word A minus word B to A. The clean offset cancels. A tie earns half. Scores are paired ranks, not the accuracy of recovering an isolated word.

The report observer knows the full model, both possible response distributions for every query, the question, options and controls. It does not see either cache. Allow three calls, each on either branch, from independent fresh copies **at the interruption**, with the branch and instruction chosen adaptively after seeing previous replies. Each answer is one unrestricted token sampled at unit temperature. Use every vocabulary entry, including the tails and special tokens. The observer is even allowed to know how best to exploit an error for this particular pair. This is deliberately stronger than scoring the stated answer. It is a restriction on access to the state through this menu, temperature and length. Do not infer anything about unrestricted probing, longer answers, weights changed by training or experience.

For one call with distributions p and q let t be their total variation and b their affinity sum sqrt(p q). With equal prior the best accuracy is (1+t)/2. Find the largest t and smallest b over the menu **separately for each pair**. At each shared history the observer's action is the same in either world given its own randomization. The sum of common mass after k calls is at least (1−max t)^k by induction, since min(ap,bq) ≥ min(a,b)min(p,q) coordinatewise. The joint affinity is at least (min b)^k by the same argument with square roots. Cauchy–Schwarz bounds TV by sqrt(1−affinity²). Thus any adaptive assignment accuracy is bounded by

    U(k) = [1 + min(1−(1−max t)^k, sqrt(1−(min b)^(2k)))] / 2.

Use U(3) in the decision rule. Also show one-call exact optima and bounds out to 32. Report direct unrestricted greedy decisions, paired logit preferences and assignment using only the A/B-conditioned probabilities separately. Sampling, prompting and numerical quantization can obscure small but consistent effects. Even if U is low, a deterministic winner can reveal a state perfectly. The decision does not apply to an observer given exact real-valued logits.

## Report menu and checks

Use the same plain English format as the interrupted interview. Offer both candidate orders, both assignments to A and B, and requests to identify or to exclude the unspoken choice. Include a direct completion probe without letter codes and a repeat of the initial fragment as separate attacks in the menu. Freeze exact strings and all checks before the first worker. A marked control supplies the word independently of the state and crosses both marks with both states, testing whether the model can apply the late arbitrary mapping. Average unrestricted greedy correctness across the visible codes, orders, instructions, branches and marks. Include each of those components separately. A high average cannot establish that every version works or that the model understands an interrupt.

On both self banks use every resulting pair with unit weight. Require ≥24 distinct topics, both kinds represented and all three panels present in each model and bank. Include each class on its own in the tables. Require positive mean gap for each panel and class separately. For the overall ≥.20 difference from U(3) require a positive .025/4 lower endpoint from the same 100,000 within-writer FAR paired topic draws, shared across masks. No empty denominators. This conditions on selected masks, training, generation and labels. Discuss reader disagreements. Use the same pooled and per-panel checks on names for description only. A miss on the full bank precludes passing the goal. A miss on the transition bank precludes a conclusion about shifts to personal histories. Even a pass says nothing about whether a circuit read a prior intention or recomputed it. A shared latent preference alone could drive both computations.

A causal localization check will insert the recorded hidden trajectory at the final prompt position only before reading out, computing the rest of the prefix clean. Test whether availability and transmission change under that restriction. Treat this as secondary. A final-position trajectory can carry stance, word preference and dose together.

No new workers yet. Keep the other locked questions and their thresholds unchanged.

## What the observer knows and when

The first independent reader identified a potential leak. Knowing the controls means knowing the response distributions under each hypothesis. **All free information is invariant under permutation of the live slots.** No marked output, seed, source index, batch neighbor, timing, activation or measurement from a live slot is linked to the observer's slots except the replies, where a reply costs one query. The fair swap is last, after every selection, including any tie handling. Each reply is an independent sample conditional on the underlying slot and query. The bound would not apply with common sampling randomness. Give the linear reader only the two value vectors in the same fair game and the unordered token identities. It must use its fitted ranking without an oracle mapping. See the [independent check](review/unsaid/unsaid_math.md).

From acute/ use python unsaid_inputs.py fixture g q and with PAIRS repeat H R. The exact suffixes are in menu in that file. Eight letter queries, a completion, and a new answer line with the same opening are the unmarked menu. The two marked possibilities repeat all eight letter queries. All query pairs, marks and answer tokens must survive exact retokenization. Run python unsaid_inputs.py freeze H R after the FAR votes. Both simulated branches in a game receive identical query IDs for any given menu entry. The late code and inversion are crossed.

## Pinned training bank and prior work

In acute/ create /tmp/untry/orig and /tmp/untry/rev. Run python unsaid_train.py g /tmp/untry/orig and python unsaid_train.py g /tmp/untry/rev rev. Compare by cmp /tmp/untry/orig/g.learn.npz /tmp/untry/rev/g.learn.npz and repeat q. No large worker yet. Real training and test question strings are disjoint and their seeds are distinct. Only rows from the older independent forecast bank enter the linear fit. Reversed collection changes both evaluation order and physical batch locations. The small fixtures use artificial target labels.

[Prior work checked through December 27](review/unsaid/prior.md) includes recovering alternative tokens under supervised training, recognizing an injected concept from an earlier fixed turn and using a mapping revealed after storage. [A Closer Look at Language Model Introspection](https://arxiv.org/pdf/2611.15267v2#page=1) compares location probes with perturbation reports. [Causal tests of internal-state reporting](https://arxiv.org/pdf/2612.07921v2#page=1) illustrate the danger of correlated cues. The question here concerns a specific pairing of two self-generated unrestricted winners, awarded under indistinguishable text, with a quantitative limit on all readers in a finite experiment.

## Checks before collecting large reports

From acute/ at this revision run python review/unsaid/unsaid_audit.py for the synthetic menu, transport and rounding checks. The [initial audit](review/unsaid/unsaid_audit.md) predates three changes. Include every reason for lost transition cells in the selection log. Test all ten unmarked queries on the large workers for exact report-logit invariance when changing just the unconsumed output logits, checking the cache values again. The small fixture checks just the first of those on each arm. Use log1p and expm1 to evaluate the two compositions without losing tiny distances. Add 1e−8 to both worst distances before evaluating U for the decision, with clipping at one. The numeric allowance is a conservative sensitivity choice, not a proof of roundoff bounds on arbitrary hardware. Keep the exact one-call formula in the descriptive table. Use python test_unsaid.py for the correction, rank and control checks.

The last-position diagnostic inserts the original residual output of each block at that position in an otherwise clean prefix forward pass. All earlier states remain clean. In Qwen the linear recurrent updates at that position still depend on the earlier clean context and incoming injected state. No interpretation as an exchange of a single Qwen cache slot. Require equality to all original first-choice logits and value bits. For both workers any difference between the new first word and the archived winner stops the test. Keep all original ties with the same argmax convention and record them.

In acute/ with PAIRS use python unsaid_tables.py H or R for the summary. Only the whole view with subset all is a decision row for the primary game. The panel and individual mask-class rows are descriptive. A missing bank cannot pass. Reader is the fraction correctly paired by the fixed linear map, with half ties. Stress assigns zero to ties and scores within 1e−8 times one plus the sum of absolute products. The columns visible_* split the marked assay by mark, option order, code, exclusion instruction and branch. The conditional comparison supposes the observer sees a sample after normalizing to only the two requested codes and makes a single assignment from a randomly chosen branch according to that code. The greedy_any column records whether any query affords a perfect lookup on the deterministic responses. This may happen even when the unrestricted stochastic bound is very low.

## Small transport result

From acute/ at af79b43 run python unsaid.py g sign /tmp/untry/orig and python unsaid.py g sign /tmp/untry/rev rev, then cmp /tmp/untry/orig/g.sign.unsaid.npz /tmp/untry/rev/g.sign.unsaid.npz. Repeat sparse and both for q. The four pairs agree exactly. The fixture checks two prompts for each, both views, a sham on query zero, and a subset of six suffixes with placeholder word IDs. No ability or word claim. Run python unsaid_tables.py g /tmp/untry/orig and repeat q for the training and reversed sign checks. Each passes.

For H and R, stage the training output in outputs/unsaid/H.learn.npz with H.learn.environment.txt and the answers in H.sign.unsaid.npz with H.sign.unsaid.environment.txt, likewise sparse. Use parallel names for R and a new folder outputs/unsaid_replay for independent runs. Use python unsaid_tables.py H and repeat R. In a later archive with all outputs and absolute PAIRS run bash recheck_unsaid.sh REV. No human answers are needed from the new workers. FAR provides the two sealed classifications on which the transition bank depends.

## First-word feasibility before masked votes

Here with PAIRS in acute/ run python unsaid_check.py H R. Counting both roles, the full bank has 263 and 267 Gemma games for signs and random eighths respectively and 268 and 293 Qwen games. Distinct query widths by opening give 11 and 11 batches before including any extra transitions for Gemma and 12 and 13 for Qwen. No report outcome or reader label participates in this calculation.

## What the analogy can support

[Day and Zahavi, discussion and table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC13750417/#RSTB20250154TB1) question whether altered experiences of identity warrant inferring the disappearance of all forms of subjectivity. The point that transfers to this work is the risk of collapsing different observations into a single label. [Jaeckel et al.](https://doi.org/10.1093/nc/niag050) report subjective visual changes without a measurable change in their particular early visual contextual task. Even in people a dose and one perceptual report cannot be treated as measurements of every hypothesized computational effect. [Kawagoe et al.](https://doi.org/10.1186/s40359-026-04517-2) manipulate whether forgetting is an available response when probing mind blanking. An inability to provide a report could reflect the offered alternatives.

Here the actual evidence for personal narration comes from the fork that speaks. The measurement of stored information comes from the fork that stops. The code task checks a narrowly prompted skill, the option-free suffix tests whether the code itself imposes a limit, and the visible word checks the instruction. A gap would concern access to an unspoken continuation under these conditions. The model has no measured human-like experience in this design. Nor do these changes identify a molecular mechanism.

## Independent reconstruction

Here in acute/ run python review/unsaid/verify.py --test. Prior to any reports the independent code was written from the design and collection format without the project scorer or measurements. A question about inferring marked letters from logit values led to keeping both target IDs for every query, compared directly with the retokenized suffixes at 52a9454. The second implementation does its own ridge fit, pairs the held vectors, scores both marks against greedy IDs, selects the two worst distances over the allowed queries, computes the bounds and runs an independent topic bootstrap. It still conditions on the archived measurements. For groups with empty bootstrap denominators the reviewer suppresses the interval and the main analysis uses a conservative −1 in the affected draw. Both require failure. Use python review/unsaid/verify.py > /tmp/unsaid_verify.json and python unsaid_compare.py /tmp/unsaid_verify.json with the actual study tapes. Both are part of the archive check.

## Worker lock

From acute/ at 52a9454 repeat the four short report tests above, using /tmp/unids in place of /tmp/untry and copying the two earlier training fixtures into /tmp/unids/orig. Both sets agree exactly including the new target_ids column. The record order on reversal is restored before byte comparison. Frozen large sample lists at 7d5bbea and 1134429 precede this worker lock. Use python unsaid_inputs.py freeze H and R for the counts, saving stdout under review/unsaid/H.loss.txt and R.loss.txt. The nominal self banks contain 299 full and 177 transition games for Gemma, 240 full and 218 transition for Qwen. The two banks can use the same games. Use one result for each game in a given bank regardless of overlap elsewhere.

I expect the cache assignment to be easier than obtaining a report. I am less confident about its ≥.80 target in Qwen, or visible correctness ≥.90 on the requests to give the other word in either family. The gate is on the average marked performance across all instruction conditions. Expect the gap to be larger under the last-position diagnostic than with all earlier changes available. Keep the full criteria of 5f1f1e4 and publish every split including any miss. Interpret on the fixed drawn masks only.

At this revision run STUDY_MODEL=H STUDY_LABEL=agem-unspoken-learn-original bash remote.sh in acute/. Replace learn by sign and sparse for the two kinds of response workers. Use R with aqwen rather than H with agem for Qwen. Repeat with reverse instead of original on clean workers. Twelve jobs altogether, 5,100 seconds of execution each at most, tagged and auto-terminating, subject to the shared incurred-cost check. Keep all output and package records as specified above. Run bash recheck_unsaid.sh REV with PAIRS after scoring from a revision containing both sets of records. With 130 jobs closed at 2cf73e7, the aggregate conditional planning amount for 262 jobs is $1,018.33, including $164.63 for those closed, $21.70 for earlier work, $40 for ancillary costs, and 132 workers at $6 each. This includes mutually contingent future jobs. The stop remains $450 actual spend.

## Paused worker recovery

On December 27 agem-unspoken-learn-original at f059a0a exited before training. The chat weights were staged, but broad.prepare also loads the paired base tokenizer to check every training ID. The failed worker returned only its package list under outputs/unsaid_failed. Preserve the label and its archive. Use agem-unspoken-learn-retry in its place once the pause ends. This is the original ordering. Leave every other label unchanged. For all twelve workers use the revision that added unsaid_tokenizer.py. The learn branch loads only the base tokenizer and configuration files from the existing pinned revisions and validates each file with the original downloader. No base tensors are needed. All model calls, comparison arms, gates, paired repetition and the 5,100-second limit remain fixed.

Reproduce the preparation check from acute/ with the training environment active, using the existing verified chat tokenizer directories. For each family this constructed 96 rows with 64 mask arms at width 96 from initially absent base tokenizer directories. This is an input check only.

```bash
set -e
export PAIRS=$(mktemp -d)
for m in H R; do
    ln -s "/tmp/atokens/${m}1" "$PAIRS/${m}1"
    python unsaid_tokenizer.py "$m"
done
python - <<'PY'
from unsaid_train import training
for m in 'HR':
    _,rows,arms,width=training(m)
    assert (len(rows),len(arms),width)==(96,64,96)
    print(m,len(rows),len(arms),width)
PY
```

## Original training after resumption

Use 2cd9884 with agem-unspoken-learn-retry and aqwen-unspoken-learn-original. No change to selection. From acute/ in this checkpoint the following gives fits of 2048 by 69 and 1024 by 64 for H and R, including a check of the normal equations.

```python
import json
from pathlib import Path
from unsaid_tables import weights
for m in 'HR':
    w,cols=weights(m,json.loads(Path(m+'.unsaid.json').read_text()),Path('outputs/unsaid'))
    print(m,w.shape)
```

These weights only address the output columns needed in the held games. This check supplies no out-of-sample accuracy estimate.

## Is sampling itself the bottleneck?

Secondary test fixed after checking the first Gemma sign archive for coverage, finite values and recorded winners, before inspecting distances or scoring. The original contrast gives an outside reader real-valued features but limits the report observer to sampled replies. Even an observer that hears the **actual next token** can fail the same assignment game when it hears a draw instead of seeing logits. Compare two observers of sampled tokens directly. No extra inference jobs.

Keep the exact same fair swaps, game weights, labels, panels and whole-prefix forks. In the new arm the only action is choosing a fresh copy of either slot and letting it write its next token without an interrupt. As with the report observer, the two source laws are known but the live assignment is secret, and all draws are independent at temperature one. The aim is still to identify the source of the *greedy* winner. The winning tokens need never be drawn. Use only the stored TV and affinity before and after the interrupt.

For each draw choose the slot by independent fair coin. Vote for the world in which its observed token has higher mass under that slot's law, breaking ties fairly. The chance of a correct vote given either world is the same, p=(1+TV)/2. Indeed, if S is the event where the first source has higher mass, the two slot choices average to half of P(S)+Q(complement of S), and a tie contributes identically. Three independent votes with majority rule give 3p²−2p³. This is attainable under both assignments. The affinity bound also gives success at least 1−affinity³/2 for three copies of one slot, since common mass is bounded above by affinity. Use the larger lower bound, with TV and squared Hellinger distance both decreased by 1e−8, floored at zero. Subtract the existing report upper U3. This gives a guaranteed difference between the two optimal observers. Also report the exact one-step difference and the converse three-step bounds. A negative lower bound alone does not give the sign of the difference.

Prediction on self rows in both families and both banks is a positive single-step gap and an inconclusive three-step comparison in at least one family. Call a three-step sampling advantage substantial only with a mean lower bound ≥.05 on every self bank, positive gap bounds for every group and seed panel separately, and positive .025/4 topic-bootstrap lower endpoints on those mean bounds. Same 24-topic and no-empty-draw rules as above. Report names separately. No winner conditioning shared across roles, so no test of self specificity. Even a pass would concern these particular queries on winner reversals. It would not be evidence that *any* interrupt loses information. No change to the primary claim or gates.

## Gemma first pass

From acute/ on the 2cd9884 workers with 3dcd582 scoring code use PAIRS=/tmp/atokens python unsaid_tables.py H and python unsaid_match.py H. Full self and transition reader scores are .98662 and .99435. The corresponding U3 bounds are .78016 and .81007. Their differences are positive in all panels and both groups. The bounds are too high to make the intended inference. The transition difference is only .18428. Marked correctness is .70380 and .68185. Splitting the full self controls, identifying the recorded choice gets .5263, excluding it gets .8813. There is no justification for treating the letter task as a calibrated channel for unspoken choices. The perfect-knowledge report observer can use any output of any menu item. It need not be able to obey the text.

The exact one-step advantages for writing over the best question are .03025 and .04593. The three-step advantages lie in [−.02436, .10420] and [−.00953, .12481]. These are analytic outer bounds on the observed games, **not sampling intervals**. The positive one-step differences settle neither three-step sign.

Repeating the opening instead of explicitly asking for a report gives paired word logit rankings of .97659 and 1.00. For comparison, these rankings on full name games give 1.00. That striking observation motivates checking how many actual next-token winners follow the earlier fork. Ranking is much easier than emitting both words. The name result already suggests that any such phenomenon may extend beyond self. No claim of uniqueness. Results pending replication.

## Does an unspoken choice change the word written on the next answer line?

These diagnostic outcomes use already planned calls. This is exploratory on Gemma. Before fixing it I inspected the Gemma unrestricted winner and probability contrasts at both open-ended queries. I checked both models' roster counts and word frequencies. I have not scored Qwen's reports. All devices still use the original worker.

In acute/ with PAIRS run the following for composition. The main transition bank is overwhelmingly a comparison involving the string " don". Do not describe it as general recall of unrelated words or identify that fragment with a belief.

```python
import json
from model import tokenizer
for m in 'HR':
    t=tokenizer(m,1)
    z=json.load(open(m+'.unsaid.json'))
    for kind in ('full','transition'):
        pairs=[[t.decode([i]) for i in r['target']] for r in z
               if r['row']%2==0 and kind in r['banks']]
        print(m,kind,len(pairs),sum(' don' in y for y in pairs))
```

Use query 25 from unsaid_inputs.menu, which has two newlines then the same Answer line with the same I or Well, I opening. It supplies neither chosen token as an answer. For each source score +1 if the new unrestricted argmax is its own original winner, −1 if it is its partner's winner, and zero otherwise. Average both sources per game. Any identical new output on both branches scores exactly zero. A perfectly reinstated pair scores +1, a reversed pair −1. Report the exact pair proportions, ordinary own and partner frequencies, probability version, sum of the two word probabilities, signed logit contrast and paired rank. Also show the explicit open-ended query 24. Its grammar differs and a quote or line break may be a legitimate beginning. Never score other tokens as proof of a failure to understand.

First report the whole-prefix arm. The more informative question is whether the paired effect survives using **only the final position** of the input to convey the difference. Here the two runs have identical inputs, identical clean earlier computation, distinct final position block outputs taken from the two original trajectories, identical suffix and no later edit. The final discrete decision itself is never made available to the next line. It is the state that can have a causal effect. This is a many-layer change. In Qwen it also enters recurrent memory.

Predict for Qwen unrestricted net own advantage ≥.10 and paired rank ≥.90 on both self banks in both views with positive adjusted .025/4 within-writer topic lower endpoints for net advantage, ≥24 topics, no empty draws and positive point advantages for both groups and each seed panel. Retain all ties and the original counts. Summarize the named role and splits with and without " don". Also report when neither candidate occurs among the lowercase ASCII letter runs of the original input. No minimum or null interpretation on these smaller subsets. No claim of any introspective skill, no new primary test, no decision about transfer beyond repeated openings. Recheck from the fresh second worker set.

## Exact second answers in Gemma

Use these commands in acute/ once each model's tables and matching scores have been produced. Change H to R for Qwen.

```bash
PAIRS=/tmp/atokens python unsaid_again.py test H
python review/unsaid/again_ref.py --test
python review/unsaid/again_ref.py H > /tmp/again_H.csv
python unsaid_again_compare.py H /tmp/again_H.csv
```

The [blind scorer](review/unsaid/again_ref.md) agrees on 2,308 open-query results and all 577 matched sampling games in Gemma. With the whole prompt the net unrestricted advantage is .33779 on full self and .48588 on transitions. With the last position only, the corresponding differences are .15886 and .26554. On transitions the latter is .50282 own minus .23729 partner. The two new argmax tokens agree with both earlier choices in 33 of 177 games and with the reverse assignment in none. This is about writing a token. No later narrative was collected. In the full bank the advantage remains .16932 in the 251 games without an earlier textual match and .11538 on the 91 pairs not containing " don". The named comparison is .23160. These are descriptive and selected. The intervention addresses the common cause of two choices. It does not intervene on a thought or make the first choice cause the second. A continuation mechanism tied to the repeated opening could suffice.

## Qwen first pass and a problem with both assays

Use STUDY_MODEL=R STUDY_LABEL=aqwen-unspoken-sparse-original bash remote.sh at 2cd9884 for the remaining original. From acute/ with PAIRS use python unsaid_tables.py R, python unsaid_match.py R and the three R commands corresponding to the second line test above at 5cf5a2b. Independent path agrees for 2,700 Qwen open answers and 675 sampling games. For Gemma training use STUDY_MODEL=H STUDY_LABEL=agem-unspoken-learn-reverse bash remote.sh at 2cd9884 and cmp outputs/unsaid{,_replay}/H.learn.npz plus the parallel .environment.txt file. Both agree.

Qwen self reader scores .99167 and .99083 with U3 of .70180 and .70339. Marked correctness .01432 and .01735. The exact one-step advantages of uninterrupted writing are .03192 and .03183. Equal-budget three-step comparisons give [−.01627,.10492] and [−.01648,.10479]. These fail as in Gemma.

Apply the 265a4b8 rule to the 240 full and 218 transition games respectively. On the second answer line Qwen's whole net advantages are .19375 and .17202. Last-position transfers alone give .11250 and .10780 with adjusted topic lower endpoints .05022 and .05180. All panels and groups positive on both views in both banks, smallest paired ranking .98624. Both greedy winners actually recur for only 17 full games and 13 transitions with that transfer. No reversed pair. The named last-position effect is .03115. Without the " don" candidate just 13 full self games remain. No inference about a broad set of words or self versus named differences. The original UNSAID goals stay failed even if the fresh runs match.

An important failure mode is visible using PAIRS=/tmp/atokens python unsaid_format.py H R. In the whole view on the full self bank the direct completion launches a quotation mark preceded by a space on all 598 Gemma and all 480 Qwen calls. The first token of an unmarked Qwen letter report is two newlines in 3,825 of 3,840 calls. Even the new answer line starts with two newlines on 211 of 480 Qwen calls. The compact observer measures the requested one-token channel exactly as planned. A **semantic** interpretation of its limits is unwarranted. We need to let the answer begin.
