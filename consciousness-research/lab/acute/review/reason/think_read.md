# Independent check of the deliberation readout

I reviewed the design and worker at 7b9109c before seeing any deliberation results. I used local tokenizers and the earlier TRIAD and REPORTING archives. No later scoring code, model weights or actual deliberation worker outputs entered this check.

## Reproduction

Run from acute/ with the frozen tokenizer environment. Set PAIRS to the local tokenizer directory. These commands write one line per pair and arm, including controls and names.

```sh
export PAIRS=/tmp/atokens OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1
python review/reason/think_read.py --test
python review/reason/think_read.py H shared /tmp/hs.csv
python review/reason/think_read.py R shared /tmp/rs.csv
python review/reason/think_read.py R native /tmp/rn.csv
```

Omitting the CSV path writes to standard output. Counts go to standard error. The default requires identical decompressed original and reverse worker tapes. Use `--source replay` or `--source original` to score just one set. If a replay-only archive renames the reverse directories to the original names, use `--source original`. Baseline TRIAD and REPORTING archives, the TRIAD ballots and packet hashes, reporting_inputs and elicitation3.txt are needed.

The verifier imports no project modules. It reconstructs the masked TRIAD displays, binds both ballots by packet hash, reapplies the display filters, preserves the physical role of each generated fragment, and derives controls by zero-based triple index. The resulting anonymous keys must agree exactly with REPORTING. It carries source identities through permutations to select the correct displayed letter. It never uses a reverse-bit formula on the path from tapes to CSV.

The verifier constructs the chat wrappers and slot boundaries directly, without a placeholder search. It checks every original-order direct input against archived form 3, each generation input hash, each filled request hash and length, source notice, thought identity, first stop, rotated neutral text, repeated evidence, headers, coverage, and within-width repeatability. It checks winner and normalization consistency against the logged maximum and two letter logits. All oriented terms are summed as exact rational values before taking the sign. The restricted tape fields cannot prove the supplied maximum is the actual maximum over the whole vocabulary. The script does not rerun the neural network or certify environment provenance, bootstrap inference or interpretive gates.

## Counterexamples and limits

* Counting the correct letter by fragment order and target alone reverses every prompt-swapped truth value. Using a fixed order of source labels reverses half the marked controls. With identical fragments a marked pair is ordered by the sorted prompt identities and the notice still identifies the letter. An unmarked tie earns half only on literal A/B and always half when pooled. Giving every literal answer half on an unmarked tie rewards nonanswers.
* Every eighth triple includes index zero. Selection is across the complete eligible list within model, never reset at a seed, shard, pair or prompt order. Each unmarked triple supplies both self pairs and the name pair. The two self pairs have equal representation.
* Eight requests give one signed sum. Averaging two four-request decisions differs when the two prompt orders have opposite signs and unequal magnitudes. A constant A winner with stronger margins on A-correct cells gives literal .5 and pooled 1. A nonletter on every request can give literal 0 and pooled 1. Checking argmax only inside A/B misses both cases. Tied maxima use the smallest token ID. Gemma byte IDs 303 and 304 decode as A and B but fail the locked exact-token rule. A tied A/B logit does not by itself imply a literal tie.
* Searching for the first occurrence of the slot placeholder is unsafe. The word used for that placeholder also occurs in frozen evidence. The worker requires a unique occurrence with the entire expected suffix. Independent encoding of the left and right parts directly avoids that dependency. Extracting Copy by splitting an already formatted string would be vulnerable to the separator appearing in arbitrary future content. Splitting the template before formatting avoids that. Matching token counts equates final positions only across filled arms. Direct has no shared slot delimiters.
* Qwen disabled ends with the opening tag, a double newline ID, the closing tag and another double newline ID. An active prefix has a single newline after the opening tag. Immediate closure is therefore a different input from disabled, even with an empty thought. A close in the last decoded position counts as closed. An earlier malformed stop takes precedence over a later close. Neither stop token nor anything after it belongs in the replayed slot. The closing separator is imposed even after a cap or malformed stop. The notes in native mode are separate for each marked or unmarked target. Shared notes are reused across both targets and the matched marked controls.
* The worker stops on a set of token IDs. Gemma has no single thinking-tag ID. It can spell a tag with several ordinary IDs. Qwen can also produce an equivalent string using other IDs, and several tool and code markers are ordinary tokens under its tokenizer. The verifier counts these cases without editing or excluding them. Claims about every possible textual delimiter or every special-looking string would exceed the implemented stop rule.
* Prompt reversal removes a fixed position bias from the pooled contrast. A response that depends jointly on target identity, the displayed fragment and its position can survive balancing. Moreover each native target has its own independently generated thought. No pooled accuracy implies that a single answer reliably reports the assignment.

## Synthetic validation

The built-in test exhausts all 13,284 A/B/other winner vectors over four and eight requests under both source orientations. It also isolates each cell, tests unequal margin magnitudes, exact cancellation, nonletters, marked and unmarked display ties, alias IDs, tied maxima, missing cells and first-stop precedence.

For an end-to-end check I used a temporary export of 7b9109c. I supplied synthetic token sequences and controlled logits to the original input builder, retaining archived form 3 scores on the original direct order. The fixtures included empty, capped, early and last-token stops, repeated and malformed endings, ordinary tokens spelling a thought delimiter and byte aliases. A second calculation used archived REPORTING bank orientations and the parity rule on these fixtures. Identical copies of the synthetic files exercised the replay comparison. They cannot establish actual reverse-run agreement.

The independent permutation calculation and the parity calculation agreed on every synthetic row for all three outcomes. The H shared fixture had 85,824 requests and 10,728 CSV rows, R shared had 20,928 requests and 2,616 rows, and R native had 10,464 requests and 2,616 rows. Separate corruption tests rejected a changed reverse file and a duplicate JSON field. These checks support implementation agreement on the locked displays. They say nothing about the empirical effect of reasoning.
