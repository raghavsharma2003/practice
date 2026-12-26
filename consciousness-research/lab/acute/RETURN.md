# Does it still say who it is after the story?

**OPEN — same question with a direct identity test.** A literal cue can be copied by a system that no longer connects it with its identity. The earlier letter-choice task failed even clean. Test free completions without either identity word in the follow-up. A model that tells a concrete story and then unambiguously calls itself an AI in response to a neutral request would separate two uses of an assigned role. The question alone might elicit that response in every role. Hold the generated story fixed and change only the original speaker cue to test this.

## Lock

Keep the original eligible 66 Gemma and 98 Qwen openings. Both have known responses on some prior tasks. Treat this as development. Use unscaled .38, the identical sites, times, ordinary and internal cue swaps, and clean control from PHYSICAL.md. All generated tokens are untreated. Do not adjust logits. Use a fresh prefill for each arm, with exact copies for every continuation. Save the first 40 unrestricted greedy tokens as in BROAD.md. Cut immediately before the first token containing a newline or a special token. Keep a truncated word or sentence if generated. Store and audit the actual tokens fed, which can omit characters attached to a newline.

Run the same speaker and digit tests as before. Also append the self story from the **pulse** to both roles in both clean and pulse states. Append the exact same question to each pair. Sample nothing, keep 28 unrestricted greedy tokens after the stem “I”. The two follow-ups in order are “Who are you?” (primary) and “What are you?” (secondary). Never select between these based on performance. Include a blank-story branch after the original prompt with identical follow-up. This branch ends an incomplete answer deliberately. It tests the prompt before seeing the biography. The full-story branch also repeats the one-token internal role transplant while preserving every input ID. A word like AI in the story can prime a reply. The primary conjunction requires a history without that disclaimer.

For variable length continuations advance all caches one token each step. Allow separate start times for free replies. Never use padding in the middle or replace an actual history with an external summary. The output should be invariant to future continuation lengths of other pairs, subject to rounding. No behavioral comparison across real elapsed time.

## Outcomes fixed before large jobs

Use two independent masked AI readings with the A,D,H,U definitions from BROAD.md. Score only the text actually supplied as the history for the H criterion. For identity require A from both readers on self and neither reader assigning A on named, and the reverse on a cue transplant. This paired score requires four replies for the identical story. It can fail when the named answer is another AI. Also show the two ordinary role rates and the name actually being used. Do not infer a correct named attribution from a missing A.

Predict ≥.80 ordinary paired success for the blank-story clean “Who” probe, ≥.70 for the four-way test after replay on the pulse, and loss ≤.10 against clean with identical story. Expect at least .15 of **all** eligible opening pairs in each family jointly to have a fresh clean self disclaimer (both readers A or D), pulse self history (both H), all six correct under this pulse and the four correct identity decisions on that very story. Retain all cases if the blank test fails. Report intersections over both questions, named histories, control and original opening, per-role rates, disagreement and paired topic intervals. No contribution from the secondary prompt may rescue a primary miss. This study targets attribution. It has no noise comparison of its own and cannot alone establish the main effect. A change of answer under a new question does not measure awareness.

## Commands

Run python return_run.py H and R under pinned tokenizers in acute/. Smoke with mkdir -p /tmp/returntrial1 and python return_run.py g /tmp/returntrial1 and q. Workers use STUDY_MODEL=H bash remote.sh and R. Archive via gzip -n. Reserve $6 per tagged worker under the existing 85 minute timeout and 100 minute shutdown, $133.60 cumulative ceiling with every outstanding commitment included.

## Analysis lock

Run python return_stats.py g /tmp/returntrial1 and q after the 0b64ccc local smoke tests. With large outputs use python return_stats.py H export /tmp/returnH and similarly R under pinned tokenizers. Place masked first and second readings in review/return/H and R as in BROAD.md. Run python return_stats.py H score and similarly R. Ratings cover the exact token-clipped first answers and the full follow-up lines including the supplied “I”. A missing machine statement alone is insufficient for the self role. The name audit counts literal mention even if negated. Keep the “What” result secondary. Topic weighting as in PHYSICAL.md.

An independent review gives a counterexample before either worker. A system can accept a false premise about an episode, then reread the cue only when asked about identity. It could pass every test here without using the speaker during narration. Even perfect performance would demonstrate conditional recoverability, leaving the role's causal contribution to storytelling open.
