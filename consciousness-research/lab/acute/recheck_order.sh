#!/bin/bash
# Run after recheck_paths.sh has separately reproduced the compact input arrays.
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer path}"
[[ "$PAIRS" = /* ]]
revision=${1:-HEAD}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$revision^{commit}"
git archive "$revision" -- "$lab/*.py" "$lab/*.json" "$lab/*.tsv" "$lab/order_inputs" \
    "$lab/outputs/channel" "$lab/outputs/order" "$lab/review/paired" "$lab/review/twostories" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$work/original"
mv outputs/order/*.csv "$work/original/"
python order_stats.py H
python order_stats.py R
python order_bound.py H R
python overlap.py H R
python assignment_check.py H R
python twostories_stats.py H score
python twostories_stats.py R score
python twostories_count.py H R
for f in "$work"/original/*.csv; do cmp "$f" "outputs/order/$(basename "$f")";echo "PASS $(basename "$f")";done
