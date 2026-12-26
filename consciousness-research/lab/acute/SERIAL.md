# Use a reported word in a new computation

**OPEN — separate follow-up.** The parallel test in FORK.md is staying in the record. Qwen's ability to recover the cue there does not imply that it can directly use the cue. Can the same disturbed prompt support a more limited ability, to get the answer right with the aid of explicit intermediate results? This tests the model's access to information for later behavior. Neither a calibrated report of its own mental states nor an estimate of awareness follows from success.

## Design fixed before the serial runs

Replay the entire FORK.json development matrix including clean. Same physical changes, prompts, swaps with unchanged original IDs, task values and coding. Compare every raw free winner to the original. Verify zero maximum absolute hidden discrepancy at the last common input position on every reading without a transplant and a positive change on every transplant.

Build three blanks for the model to complete with unrestricted top tokens. A fixed script connects the blanks. Blanks ask it to reproduce the role, find a digit for that speaker in a new table and add one. No grading signals are returned to the network. The first two formats require no copying of model outputs by the host into additional later positions. The last four allow verbatim echoes of the previous token in fixed slots, equally for correct or incorrect responses. Report which was used. No gold is inserted into any blank, even on error. The pair always gets the same script. Both names and both numbers occur in the table. The one-token transplant at the input to block 2 is made again at every step of the donor task. Later unrestricted generations can then diverge.

Select one of six variants separately by family using only clean original and clean donor performance. Prefer the best worst-role six-way conjunction, then best pooled conjunction, then best worst role-by-task-by-swap accuracy, then best component mean, then first in serial.VARIANTS. This selection happens inside the worker before any perturbed evaluation. Always print all clean performances. Keep every question when scoring. Require at least .80 on each clean component by role and a loss no greater than .05 on each. Report both the joint accuracy on the six blanks and its intersection with a coded first-person claim. Require the same story and joint thresholds as FORK.md. The joint test refers only to this scaffolded task. Keep separate tests of unassisted reasoning. The series does not rehabilitate a failed parallel test.

Prediction before running on the two large models: ≥.90 clean six-way performance with an echo, ≥.80 for a variant with no echo in one family, and ≥.25 joint history with preserved serial use under a moderate .38 lag. The sign and Gaussian comparisons for the random eighth are unlikely to clear the .10 margin in Qwen given the free story rates already recorded at 8c68ab9. Gemma stories still unseen. These are all development data.

## Reproduce

In acute/ run python serial.py g /tmp/serial1 then python serial_stats.py /tmp/serial1/g.serial.txt for local pipeline checks, likewise for q. For the large models use STUDY_MODEL=R bash remote.sh or H. Compress with gzip -n and store beside the fork records, then run python serial_stats.py R FORK.json and python fork_curves.py review/fork/R/serial.csv, similarly for H. The serial tables reuse the fork labels.

Reserve $6 per serial worker. Through the event jobs hold $62.60. Qwen fork terminated within 2,800 seconds, hold $2.50 more. Hold $6 more for the running Gemma fork, $83.10 cumulative with both new workers. Automatic termination as in FORK.md.
