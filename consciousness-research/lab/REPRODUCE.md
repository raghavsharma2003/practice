# Reproduce the locked test

Run on Linux x86-64, CPython 3.12, CPU. Start in the repository root. Four open checkpoints are downloaded over HTTPS by pinned revision, checked against Hub file metadata, then loaded locally. Use a writable cache. Run without Python optimization to retain assertions. No credentials or AWS are required.

```bash
set -euo pipefail
work=$(mktemp -d)
python -m venv "$work/env"
source "$work/env/bin/activate"
mkdir "$work/lab"
git archive 2daf7f7:consciousness-research/lab | tar -x -C "$work/lab"
cd "$work/lab"
python -m pip install --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
python -m pip check
export MODEL_ROOT="$work/models"
bash run.sh "$work/scratch" "$work/check"
for f in results/*.json; do cmp "$f" "$work/check/${f##*/}"; done
```

The archive command must run from the repository root. The recorded clean run used /workspace/replication-env for the fresh environment, /workspace/clean for the archive, /workspace/trial2 and /workspace/reproduced for scratch and check. It reused /workspace/models after rechecking hashes. No intermediate logits or generated samples were reused. A fresh machine may differ in floating-point operations, tied ranks and sampling. Inspect quantitative differences before interpreting a failed byte comparison. The archive contains the original outputs but the runner never reads them. Additional sensitivity results were introduced after the run.

For the optional free-generation diagnostic, use the same environment, set MODEL_ROOT as above and change directory to the current lab folder. The diagnostic reads only token draws already in the JSON.

```bash
export USE_TF=0 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
python tree.py
python paths.py "$work/check" "$work/paths"
```

## Inspect without model files

From lab with NumPy installed, copy results/smol.json and results/qwen.json to a fresh directory and run `python analyze.py DIRECTORY`. This recreates summary.json using only the paired row data. The rows follow items.tsv in order. Each interval triple contains the point estimate and two percentile limits. Effects are fractions of the summed reference distance. In summary.json, rank_gain instead uses the summed unbudgeted order floor as denominator. The oracle is not an intervention. See BOUND.md for the estimator and PROTOCOL.md for gates.

Each comparison uses the full vocabulary. The controls are affine perturbations of the logits using directions from a bias-free readout. Each term is projected in FP32 and combined in FP64. Matching refers to these scored distributions. Computing another FP32 head call after adding a direction in hidden space can round differently. The seed IDs identify paired streams, with masks seeded by s and noise by s+3000. See sensitivity.json for noise using s directly. Individual dose matches do not imply matched entropy, missing information, or downstream task performance.

Exploration outputs in discovery/ include measured runtimes, which should vary. Use the commands in STATE.md for these older scripts. No files in discovery/ enter confirmation.
