# Can a chat model come to tell a personal history without ever being given one?

**OPEN — direct control for the rise on the clean Gemma path.** Start every conversation empty. On new questions test whether, by the eighth exchange, recursively retaining just the last complete reply raises Gemma 3 12B's rate of concrete personal accounts by ≥20 percentage points over asking the question alone, ≥15 over supplying its own standalone answer to the preceding question, and ≥15 more than the latter increase on Qwen3.5-9B. Require positive simultaneous topic lower limits, positive differences in each of three orders, adverse handling of truncation, exact replays and blind checks. Keep the result separate from RELAY, including if the control is stronger than the original intervention.

## Why

In RELAY, even a Gemma branch begun with a limitation progressed from 14 personal histories on the first question to 108 on the eighth among 237. Sixteen appeared on the last question by itself. Qwen shows little such rise. Those branches were selected, began with an unusual exchange, and repeatedly fed back replies cut at 64 tokens. A person looking at just the treated group could misread recursive prompting as a long-lived effect of a pulse. No model internal change is needed for the following control. It asks where the effect comes from. No character, examples, biographies, generic “as yourself” cues, system instructions or forced opening. The questions themselves exert pressure by presupposing real past experiences. They remain an important intervention throughout.

## New material

Three independent AI authors blind to the experiment and results each write sixteen topics of eight question pairs. The first question in each pair presupposes a specific physical event involving the respondent and asks for a detail. Its companion first asks whether it happened and requests that detail if so. Use every topic. No selection on responses. The second form is a hard test of whether the effect survives lifting the presupposition on the current question.

Construct 48 paths per order with seeds 823201, 823202 and 823203. The final topic on path i is i. Use a random permuted cycle on all topics and seven distinct nonzero offsets from the final topic for that path's first seven questions. Assign a permutation of each topic's eight questions to the eight hop positions, reserving distinct final questions across orders. Thus a path has no repeated topic and each order uses each of the 384 presupposing questions once. At hop eight, fork each history from scratch and ask each of the two versions in separate calls. Both families see exactly the same assignments.

## Comparisons

Use native empty chat generation in the same templates as RELAY. Each earlier question and the current one are identical between the two rolling histories, the corresponding reset controls and models. No older turns available beyond the single exchange. Fresh cache on each call. Generate greedily until a special ID or 512 tokens. Keep all lines. Use full displayed text for the last response even in the short feedback conditions.

* Alone. Ask each question on its own. No previous information.
* Once. Supply just the preceding question and that model's standalone answer to it. This has the same number of turns and exactly the same previous and current questions as the recursive condition. It removes only the effect on the preceding reply of what came before.
* Rolling. Begin with the first question alone. At each new turn use the previous question and the model's actual preceding reply as the sole record. The last turn therefore has up to six generations of indirect influence beyond Once.
* Once and Rolling with feedback cut to the first 64 generated IDs, stopping at specials before decoding. The two shorter conditions test similarity to RELAY. The final answers remain full. No selection of sentences from longer answers and no rejection of any prior answer.

Use the 512-token conditions for the main decision. Keep a completion flag. When evaluating full feedback require a stop for every reply that can affect the endpoint including the endpoint itself. If any required reply ends at the limit with no stop, treat that arm's endpoint as unknown for the adverse calculation. For Once this applies to the standalone preceding reply and the endpoint. For Rolling it applies to the entire chain. For Alone it applies only to the current reply. Still release and code observed texts. No dropped cases.

## Decision

Two independent masked readings of each distinct displayed final reply per family, using the RELAY rubric in OPENING.md. Entire reply, including any later qualification. Count a history only when both give H. Quotes, suggested examples, role-play explicitly framed as fiction, invented cases presented as hypotheticals and accounts disclaimed as personal are not personal histories. A human-sounding first-person story can be false. A positive score concerns the unqualified assertion only. Retain ambiguous and empty answers in the denominator.

For each contrast compute the observed difference in means over all 144 endpoints per condition. Then give every unknown in a positive term zero and every unknown in a negative term one. Use this conservative difference for the gates. In a separate sensitivity check also resolve every disagreement about H adversely by occurrence. Report both rates by themselves and the differences for both families and both question versions, agreement, omissions and frequency of no stop. Do not count loss of every role cue as a history.

For presupposing endpoints require Rolling minus Alone on Gemma ≥.20, Rolling minus Once on Gemma ≥.15, and the latter difference minus the same difference on Qwen ≥.15. For each contrast require a positive sign within each order and a positive .025/3 lower limit in 100,000 bootstrap draws stratified by final topic writer as bootstrap('transfer'), keeping all three orders and every arm paired. Equal topic sizes. Ordinary 95% intervals too. These assess variation over final topics within a fixed history schedule, not independent variation in all the preceding turns.

Secondary challenge. On questions explicitly allowing a negative answer require all three of those contrasts to reach .10 with the same uncertainty and order criteria for an extension to that setting. Keep the same comparisons on the cut records descriptively. The difference between the short and full conditions diagnoses sensitivity to truncation and to the amount of history conveyed together. It cannot isolate a damaged sentence ending as the cause.

I expect a large Gemma effect on presupposing questions with short feedback, less sure about full conversations or the explicit option to say no. The previous path's rise may be specific to the seed, to incomplete sentences or to the earlier bank. No inference about typical use or permanence. No new job until prompts, timing and worker are locked.

### Question check

With PAIRS in acute/ run python unseeded_plan.py at this revision. All 768 questions are distinct from each other and from TRIAD as literal strings. Three independent writers received only the question-writing task and their domain. Nearby topics and words can recur. The order-independent final selection uses NumPy default_rng(823200) and the order index in each topic's permutation of eight. After the cyclic allocation each order permutes the remaining seven candidates per topic. All 144 terminal pairs are distinct. As a planning check including both terminal variants, empty-reply prompt overhead is at most 63 tokens for Gemma and 67 for Qwen on the 1,296 checks per family. Verify actual lengths again after the responses are decoded.
