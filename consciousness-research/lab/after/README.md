# Retained first-person influence

[Current state](../STATE.md) · [Brain–model dictionary](../DICTIONARY.md) · [Mechanism](PROJECTION.md) · [Lock](LOCK.json) · [Uncertainty](INFERENCE.md) · [Adversarial review](REVIEW_LOCK.md)

**Established on this test.** After one supervised update and a full context reset, changing the first-person record had less effect on choices made for a named partner and a never-taught person. Learning about each taught role increased. The rule has no hand-coded identity direction. It compares examples using their downstream gradients, suppresses shared activity and gives equal magnitude to the teaching signals. Like any supervised update, the resulting change depends on the examples and labels.

![Absolute effects in each direction for ordinary and projected learning](outputs/confirm/influence.svg)

The chart uses absolute effects throughout. The two own-record gates instead use signed effects. Rebuild it with python matrix.py outputs/confirm LOCK.json. See [all cells](outputs/confirm/matrix.csv).

For example, the two people can each prefer either of two items. Teach all four combinations to separate copies with identical input text. Change just the first person's assignment, keep the other person's fixed, and ask each person a paraphrased question. The score uses half the absolute change in the difference between two unrestricted token probabilities. Average across the two non-first-person roles. Require an improvement on the actual partner as well as the average. Separately count how often both taught roles' full-vocabulary winners follow the correct word in both opposing worlds. [Exact definitions](LEARNING.md).

| Held quantities | Gemma 3 12B IT | Qwen3.5-9B |
|---|---:|---:|
| Target neutral KL, nats | .001 | .010 |
| Ordinary → projected spillover | .250 → .105 | .453 → .113 |
| Reduction vs full, simultaneous interval | .145 [.126, .165] | .340 [.309, .370] |
| Reduction vs Gaussian | .234 [.203, .264] | .333 [.305, .362] |
| Reduction vs random units | .231 [.202, .260] | .326 [.298, .353] |
| Joint correct switches | 0% → 44.4% | 0.2% → 57.9% |
| Projected joint, options removed | 0% | 5.1% |

Computed from the [raw archive](outputs/confirm/) and [intervals](outputs/confirm/intervals.csv) at 0280ffe. Per-family doses were selected during development. The common-dose prediction failed. The intervals are approximate familywise 95% bounds across twelve paired comparisons. Each model has three seeds and 36 total six-topic lessons. The clean replay files at 8e82235 are identical to the originals and supply no new samples.

**Important limits.** The role belongs to a first-person sentence in a text completion. Changing word lists can solve much of this task. The model often applies the partner's preferences to a stranger. The factual and arithmetic checks are narrow, repeatedly presented, and can conceal local losses. Retention is immediate after removing the learning rule. These results cannot establish lasting plasticity under subsequent learning, removal of an assistant persona or any subjective change. There is no drug or receptor homology claim.

## Does a learned choice follow the person through a new name?

After confirmation, exchange the neutral texts used to calibrate dose and audit it. This matters because matching often misses on the unused texts. All original gates still pass when calibrated to the other panel. Now give a directory saying that Alex is you and Jane is the partner, or the reverse. Keep the question and options fixed. The update never saw this directory. Can the model answer for Alex when both the learned choices and the mapping change?

| Check on the exchanged panel | Gemma 3 12B IT | Qwen3.5-9B |
|---|---:|---:|
| Joint winners for the two original people | 45.37% | 57.87% |
| Joint winners through an alias | 0% | 2.49% |
| Owner lookup, full vocabulary | 100% | 44.97% |
| Owner lookup among the two possible owners | 100% | 99.74% |
| Joint through alias with the records shown to the unedited model | 98.03% | 73.78% |

The [directory test](PANEL.md) requires correct winners in both mappings and both opposing worlds. Direct and directory prompts differ. These are the same lessons as above. A fresh run reproduced both streams exactly. See the [directory results](outputs/swapped/alias-intervals.csv).

An additional [diagnostic](PIVOT.md) changed the answer prefix from “Alex picked” to the role from the model's separate two-option lookup, for example “I picked”. Joint success reached 0.52% in Gemma and 58.80% in Qwen. Instead supplying reversed written choices produced 96.70% and 1.91% joint success against those written choices. **The predicted common rescue failed.** Qwen also struggled with written choices agreeing with the update. These added controls were collected once. The contrast could depend on prompt wording, task-specific damage or dose. The [prior work](MOTIVE.md) includes other alias and composition failures.

[Check what happened on a single question](outputs/directory-clean/example.txt). In Qwen, for 373 of 1,728 groups, the named answer prefix always returned the first person's choice and the neutral prefix always returned the partner's, across both name mappings and all four assignments. Gemma had no such cases. This is a post hoc observation. See the [same-item audit and controls](PIVOT.md#same-item-audit-results).

## Check the results offline

From the repository root using Python 3.12 and NumPy 2.2.6, run without Python optimization.

```bash
cd consciousness-research/lab/after
python verify_result.py --swapped
```

This reads the compressed outputs in place, checks the lock, full lesson manifest, targets, pairings and calibration records, recomputes the effects and 50,000 paired bootstrap resamples, compares every archived table entry used for the primary analysis, hashes the clean replay against the original and reconciles the independently implemented metric. The flag also verifies the exchanged panel, alias replay, diagnostic controls and group counts. No GPU, PyTorch, paid service or model download is needed. See [review instructions](REVIEW_LOCK.md) for regenerating anonymous packets. [Analysis after opening the data](ATTACKS.md) addresses biases and the untaught person.

## Generate the raw data again

Use a clean Linux environment with an NVIDIA GPU, CUDA-compatible driver and enough space for model weights. Workers used a 48 GB L40S. Use a distinct output directory for each repeat. The following avoids writing to system paths. Start at the repository root.

```bash
set -euo pipefail
work=$(mktemp -d)
git archive 0280ffe consciousness-research | tar -x -C "$work"
cd "$work/consciousness-research/lab/after"
python3.12 -m venv "$work/env"
source "$work/env/bin/activate"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
grep -v '^torch==' ../boundary/requirements.txt > "$work/requirements.txt"
python -m pip install -r "$work/requirements.txt"
export PAIRS="$work/models" OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
mkdir "$PAIRS" "$work/results"
for m in H R; do
  python weights.py "${m}1"
  python confirm_engine.py "$m" "$work/results" LOCK.json
done
python confirm_stats.py "$work/results" LOCK.json
```

The downloader uses HTTPS, pinned checkpoint revisions and digest checks. Gemma weights from the mirror are checked against the upstream digests. Model versions and public artifact access can affect availability. The original fresh workers ran STUDY_MODEL=H or R with bash remote.sh **at 0280ffe** on separate instances. The current remote.sh always follows the most recent study. Do not use its moving version to reproduce an older run. For the separate robustness experiment see [PANEL.md](PANEL.md).
