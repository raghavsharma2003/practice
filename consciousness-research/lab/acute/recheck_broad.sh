#!/bin/bash
# Re-execute the analysis in an empty directory from a single committed snapshot.
# The optional second argument checks the originally delivered blind packets too.
set -euo pipefail
: "${PAIRS:?Set PAIRS to an absolute directory with the pinned tokenizers}"
[[ "$PAIRS" == /* ]]
model=${1:?Choose H or R}
[[ "$model" == H || "$model" == R ]]
revision=${3:-HEAD}
source_dir=$(git rev-parse --show-toplevel)
sub=consciousness-research/lab/acute
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$source_dir"
git rev-parse --verify "$revision^{commit}"
git archive "$revision" -- "$sub/*.py" "$sub/*.json" "$sub/*.tsv" "$sub/outputs/broad/$model.*" "$sub/review/broad/$model" | tar -x -C "$tmp"
cd "$tmp/$sub"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
mkdir -p "$tmp/orig"
mv "outputs/broad/$model.ability.csv" review/broad/"$model"/*.csv "$tmp/orig"
python broad_stats.py "$model" export "$tmp/ratings"
if [[ -n "${2:-}" ]]; then
    for p in "$tmp/ratings"/*.tsv; do cmp "$p" "$2/$(basename "$p")"; done
fi
python broad_stats.py "$model" score
python polarity.py "$model"
for p in "outputs/broad/$model.ability.csv" review/broad/"$model"/*.csv; do
    cmp "$p" "$tmp/orig/$(basename "$p")"
    echo "PASS $p"
done
