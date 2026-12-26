# Reproduction

From a clean checkout of the recorded revision in STATE.md, use Python 3.12 on x86-64 Linux. Work from consciousness-research/lab/source. The same environment also runs the experiment in ../boundary. The original host had four CPUs and 32 GiB RAM. Allow disk space for the checkpoints, scratch logits and a separate environment. No AWS access is needed. Set PAIRS to the checkpoint directory if not using /workspace/pairs. Only model downloads require network access in the run script.

```bash
python3.12 -m venv /tmp/reproduction
source /tmp/reproduction/bin/activate
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r ../boundary/requirements.txt
export PAIRS=/tmp/modelpairs
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python test_score.py
bash rerun.sh /tmp/assignment-scratch /tmp/assignment-output
```

rerun.sh verifies pinned weights and regenerates both families, the scalar audit, and independent sequential decoding on three suffixes of the first episode. It requires fresh scratch model subdirectories. To inspect differences against an archived output use `python ../boundary/compare.py outputs/g.triangle.json /tmp/assignment-output/g.triangle.json`, then repeat with q. Floating-point differences are possible across hardware or libraries. Discrepant winners or gates are material. The per-query numbers in the JSON always use recipient label order, including the donor's position probes. Only the donor summary changes the ordinal reference. Raw and conditional probabilities are distinct. See LOCK.md, SELECT.md and REVIEW.md before interpreting any score.

For the original rank protocol, from ../boundary in the same environment use `bash run.sh /tmp/rank-scratch /tmp/rank-output`. Use clean scratch directories for each invocation. The Gemma and Qwen controls are paired within speaker. The separate triangle experiment pairs at the episode level. Timing numbers in exploratory console traces are not reproduction targets.
