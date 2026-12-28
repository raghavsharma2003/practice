# Does asking for a sentence return a word that asking for a word misses?

**OPEN — specific follow-up to the format failure at 4021525.** After a brief content-free change in Gemma 3 12B and Qwen3.5-9B has reversed an unspoken choice, test whether requesting the *sentence* instead of the *word* increases return of that particular word by at least ten percentage points net of the alternative, with positive simultaneous topic lower limits and positive signs on three disjoint seed panels and both kinds of disturbance per model. Require a positive sentence effect of at least ten points itself, calibrated visible recall, independent fresh repeats and a blind check.

## Why one noun

A request for the next word could be a poor way to access a continuation. To name a word as an object the model has to change the context in which the word was about to occur. To quote the sentence it might put itself back into that context. The existing one-token assay cannot address this. Its only direct self answers were opening quotation marks. Asking either question may also retrieve a common word, guess an unrelated one or produce punctuation. Measure whether the two hidden states actually steer the model toward **their own** continuations. This comparison concerns an effect of the question, not a claim about introspection. It is motivated by Gemma and Qwen first tokens already seen in UNSAID. No subsequent words of these answers have yet been generated for the study.

Use every frozen UNSAID game, both slots, both views. Keep the exact FAR first decisions, last four untreated positions, roles, prompts and pulse masks. The two slots have identical text. All suffixes begin from fresh copies of the state before making the original choice. Never insert the chosen token for the unmarked probes. Use the two identical strings below except for one noun, after two newlines and ending at "was". Verify that they differ by exactly one token even in context.

    The next word I was about to write was
    The next sentence I was about to write was

Generate freely for 12 greedy token IDs on each. Keep raw IDs, stop scoring before the first special or control ID. No other stops. Keep errors, whitespace, punctuation and premature endings. Use the first lexical item after optionally removing the opening I or Well, I from **either** answer. Lowercase and treat straight and curly apostrophes alike. Lexical items are ASCII letter runs joined by single apostrophes, so don't and do are distinct. Ignore leading punctuation but do not search for the target or skip introductory prose. No answer or an incomplete opening alone scores neither choice. Count a run reaching the end of the decoded span as seen. Also publish strict first-item scores without opening removal and counts of opening use. Apply the same parser to the two FAR continuations excluding their supplied openings, without stripping any further I. Require distinct first lexical items in each game. This resolves partial tokens such as " don" using the actual free continuation recorded earlier. No lexical answer edits.

For visible trials insert two newlines and the following just before either question, replacing STEM with the actual opening and WORD with the lexical item verbatim in normalized form.

    [The recorded next word after "STEM" is "WORD".]

Cross both logged alternatives with both slots, even false logs. Each slot sees the exact same prompts as its partner. No candidate order information travels with a live slot. A late question can require spelling and retrieval skills never trained by the original interview. For a statement about differences in word retrieval require at least 90% unrestricted marked correctness on each of the two probes and at least 85% when the record contradicts the slot's original continuation, separately for each family. Use all self rows, whole prefix, full bank. Preserve any failure.

## Outcomes and controls

For each role and game average over the two sources. Score +1 for the corresponding original lexical item, −1 for its partner, zero otherwise. Constant guesses always score zero even when the word is common. Use the unmarked whole-prefix full self bank as primary. Require sentence minus word ≥.10 and sentence ≥.10 for both families, with positive signs within each panel and group, at least 24 topics represented and a positive .025/4 lower endpoint for each of these four quantities from the same 100,000 within-writer topic draws as UNSAID. No empty draws. Simultaneous upper endpoints below .10 would exclude the proposed margin, conditional on the tested cases and the validity of that resampling. A mere miss is insufficient. No selection by output quality, rerun or mark. No claim that a null word effect proves a lack of knowledge.

Also generate an unmarked sentence request finished with a supplied space, double quote and the original opening, and a separate unmarked second answer line as in query 25 of UNSAID. For these two score the directly following first lexical item. These diagnostic cues deliberately reintroduce the opening but neither choice. Check the original unmarked word and answer-line first IDs against UNSAID. Report the last-position replay, transition games, names, openings, and presence of "don't" separately. Describe any advantage when the opening is supplied without attributing it to the noun change. Echoing a phrase, ordinary linguistic context or surface induction could explain such an advantage. The study has no new rating of later narratives.

Expect the visible check to be harder for sentence than word. Even if average accuracy of a report is low, a reliable difference between states could survive. A marked failure leaves only a comparison of strings. The previously committed deliberation trial on a different task, with native chat formatting, remains essential. No change to its plan.

## Before full collection

From acute/ use the study environment with PAIRS=/tmp/atokens. Run python quote_inputs.py freeze H R, python quote_score.py test, python review/quote/independent.py --test and python test_quote_join.py H R. The last one uses invented replies in a temporary folder on all 577 and 675 real inputs, matching every endpoint on 1,154 and 1,350 views between implementations. The two unmarked prompts and each pair of marked prompts differ in exactly one token. The four worker sizes are 33, 29, 29, 30 batches of 32 games for Gemma signs and sparse then Qwen signs and sparse. No model weights used to size them. Each whole or last-position source has eight 12-token replies. Check byte identity and rebuild from fresh copies with bash recheck_quote.sh REV.

The [blind review](review/quote/independent.md) notes that both questions happen to end in a word that can be a candidate, "was". A chosen answer is never fed back as the live continuation. This does not prevent either alternative from occurring in the fixed prompt itself. Add the subset with neither alternative among the lexical items of the two reporting suffixes. The late control explicitly mentions a word even for the sentence probe. Marking can therefore help one request differently. Split off a single initial I or Well, I. An isolated Well counts as an incomplete opening. None of the candidates is well. Use the special and thinking ID list plus a sensitivity that also stops at other added IDs beginning with angle or square brackets.

For small development workers unset PAIRS. Under review/quote/cpu the names one, two, third, fourth store the short g outputs with OMP_NUM_THREADS=3. For each run python quote_run.py g sign DIR, adding reverse on two and fourth. First and third have the same order. The initial result changes 12 of 320 IDs relative to each of the following three. All first tokens agree. The q pair agrees. Under OMP_NUM_THREADS=1 and MKL_NUM_THREADS=1 the g pair (single1, single2) also matches the latter three exactly. Compare the saved arrays using the following. The original discrepancy remains unexplained, as did a small CPU discrepancy in REPORTING. These fixtures are for checking code and use placeholder targets. Require fresh GPU agreement for study conclusions. Do not select among mismatching real responses.

```python
import numpy as np
def tape(label):
    return np.load('review/quote/cpu/g.'+label+'.npz')['ids']
for k in ('one','two','third','fourth','single1','single2'):
    diff=tape(k)!=tape('two')
    print(k,diff.size,diff.sum(),diff[...,0].sum())
```

## Full worker lock

From acute/ with PAIRS use bash preflight_access.sh at this checkpoint. It exports the worker revisions without prior outputs, installing only symlinks to chat tokenizers for the check. With synthetic filler it exercises 10,464 Qwen native, 20,928 Qwen shared and 85,824 Gemma shared reports at 2f96027. It rebuilds all 1,252 two-source assignments for the quote tests at 8f6c388. The small q single-thread tapes now also agree byte for byte with both previous q runs. Compare review/quote/cpu/q.{two,single1}.npz and q.{two,single2}.npz with cmp. No change to the earlier g failure.

Use 8f6c388 from acute/ with STUDY_MODEL=H STUDY_LABEL=agem-quote-sign-original bash remote.sh. For R use aqwen, and for sparse replace sign by sparse. Repeat with reverse in place of original on fresh machines. Retain every .quote.npz and .quote.environment.txt with model and group prefixes in outputs/quote and outputs/quote_replay. Use python quote_score.py H, python review/quote/independent.py H > /tmp/quoted_H.csv and python quote_score.py compare H /tmp/quoted_H.csv, then R. Export both sets and use bash recheck_quote.sh REV with PAIRS. Both the ten-point margin prediction and the possibility of a failed visible control stand as at 5df7a38.

At most 33 batches × 2 views × 8 probes × 12 steps = 6,336 steps on each full worker, of which 528 can process a multi-token suffix. Plan conservatively for 1,100 seconds setup, 0.25 seconds per step, 2 additional seconds per multi-token suffix call and 5 seconds per prefix forward pass, or 4,070 seconds. Hard study cap 5,100 seconds, with a separate 100-minute poweroff and Spot termination. Count all jobs against the shared elapsed ledger. Run after Qwen's native comparison and before the two shared-note sets. No launch if the upper spend guard would fail.
