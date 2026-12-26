# Development archive

Raw files use one JSON object per line. Each lesson header defines the training stimuli, test rows and clean answers. Four-world order is ++, +−, −+, −−. The following object records the teaching logit differences and site. Every rule object includes all four output pairs and unrestricted top token IDs, all calibration steps, measured calibration and audit KL, scales and update norms. A final complete marker is required. Run python score_learning.py outputs/learning from after/ for the large-model files. Columns and thresholds in ../../after/LEARNING.md.

The local two-topic g.smoke.txt is a code check only, not a development or validation sample. Reproduce at cde2ead with python learning.py g /tmp cpu smoke. To use the same scoring code, use list(score_learning.read(Path("outputs/learning/g.smoke.txt"))) in Python. The command-line validator expects the full large-model matrix.

g.second-smoke.txt is also a plumbing test only. At the revision introducing more_learning.py run python more_learning.py g /tmp smoke, then use list(compare_competition.records(Path("outputs/learning/g.second-smoke.txt"))) with pathlib.Path. It covers single-copy, permuted and original batches plus two dose policies and a random mask. No holdout comparison.
