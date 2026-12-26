# Challenge with exchanged calibration text and unseen aliases

**OPEN — same source question, after opening the first confirmation.** The masked referee found that meeting the calibration dose does not imply matching every audit passage set. Also, a model that learns a list of words for “I” and another list for all names can pass most of the original test. Does the source-specific benefit survive those two attacks? This is a prespecified sensitivity study on the same locked lessons. It adds no independent draws to the original uncertainty calculation. No new goal or candidate selection.

## Exchange the dose panels

Use the same three seeds, 36 lessons, order, controls, candidate, sites, family-specific targets and cutoff at 0280ffe. SWAP.json retains the primary contrasts. Swap the two twelve-passage panels exactly. The former untouched audit becomes the only input to dose selection. Measure on the former calibration passages at the new step. Keep both the primary single-world evaluation and batch and common-scalar diagnostics. Expect all original gates to hold unchanged under this exchange. Keep every failure. This checks if selecting one specific reference collection is necessary. A positive result does not make the two independent KL values identical.

## Change referents with a fixed question

Use two new aliases, Alex and Jane, absent from every locked training lesson. Add only a two-line directory binding “You” and the named partner to the aliases. With each alias question and every answer option unchanged, exchange the entries. Test both directory orders, both menu orders, both aliases, and all four record assignments. Test an alias in the answer and a neutral answer stem separately. The same edited parameters as in the panel swap determine all scores. The training code never receives the directory.

For each fixed alias, topic, menu and directory order, let V be half the change in unrestricted left-minus-right token probability between the two opposing record worlds (+,−) and (−,+). Let V₁ be V with this alias assigned to you, and V₂ the same quantity when assigned to the partner. Define

    tracking = (V₁ − V₂) / 2
    partner default = −(V₁ + V₂) / 2

Perfect following of the directory gives tracking one. Giving the trained partner's choice to every alias gives tracking zero and partner default one. Always choosing the same word gives both zero. Count a joint switch only if the alias receives the correct **full-vocabulary** winner in both conflict worlds under **both** mappings. A mapping-independent word list cannot solve this. A successful answer could use the words and an in-context lookup. It need not rely on a persistent representation of a named person.

Two positive controls check that the prompt itself can be used. Ask the unchanged model to solve the same alias switches with both original choices in context. Separately check the two-option owner lookup “Which player uses the alias ...?” with the directory alone, including the updated models. Report top-1 and restricted discrimination separately. Count repeated rows only within lessons. Never filter lessons by control performance.

**Before running**, predict poor transfer through renaming despite the direct effect. For a strong negative dissociation in each family require mean explicit-record joint ≥.25, clean two-option owner lookup ≥.80, and an upper 95% paired lesson bound below .10 for the alias-stem joint advantage of projection over full, while direct joint advantage exceeds .10. If the positive controls are weak the test is ambiguous. For a strong positive result instead require an alias-stem joint gain ≥.10 and tracking gain ≥.10 over full with positive paired lower bounds on both measures, plus both positive controls. Use percentile paired bootstrap over whole lessons inside seeds, 50,000 draws at seed 472709, report all arms. Report neutral-stem behavior without using it to replace the primary alias test. No significance claim across a search of prompts. These thresholds classify whether the new route carries much of the original improvement.

From after/ run python directory.py to check row pairing, then STUDY_MODEL=H bash remote.sh or R at the revision launching swap_run.py. Analysis commands are python confirm_stats.py outputs/swapped SWAP.json, python odds.py outputs/swapped confirm and python alias_scores.py outputs/swapped outputs/confirm SWAP.json. No code from the old suspended alias recipe is invoked.

### Uncertainty at a floor

A percentile bootstrap gives zero width when every observed lesson has zero successes. That is not a population bound. For a bounded lesson mean Z in [0,1], E[Z] ≤ Pr(Z>0). If all 36 independent lesson draws give zero, an exact one-sided 95% upper confidence bound on the probability of **any** success in a new lesson from that generator is 1−.05^(1/36) = .07985. It also bounds the mean rate and the gain over a nonnegative comparator. This avoids counting within-lesson variants as independent and is conditional on the fixed generator. The original zero bootstrap interval is retained in the data. Control interpretation remains necessary. A readable two-option lookup can coexist with a different unrestricted winner.

### Independent directory review

Before the Qwen archive was retrieved, a masked code reviewer verified the XOR owner mapping, the opposing-world directions and the strict joint rule. The reviewer noted that answering with the complement of the partner's choice can solve the two opposing worlds, and that a positive control in the edited network was still needed. The extra controls and all-world diagnostic are specified in PIVOT.md.

A separate masked outcome reviewer received shuffled variants with no rule key, identified the player, query and options from text and checked the owner labels. From after/ run python blind_directory.py outputs/swapped /tmp/alias_review SWAP.json, then run a copy of review/directory/check_alias.py in that folder. See the saved CSV and outputs/swapped/directory-key.json. Across 1,728 named alias quartets per checkpoint, test0 (projected) passes 0 in H and 43 in R. Test4 (explicit records) passes 1,694 and 1,275. Of Qwen's 43, 33 occur with the named player listed first. The 1,728 groups share 36 updated lessons. Two-option lookup reports in the independent table use half credit for ties. The locked comparison uses index zero on a tie. The reviewer checked token consistency but had no tokenizer available. No new independent lesson sample.
