#!/bin/bash
# From a clean archive regenerate every CSV and the randomized reading packets.
# If present, the last argument contains the original packets in channelH/ etc.
set -euo pipefail
: "${PAIRS:?Set PAIRS to an absolute path to the pinned tokenizers}"
[[ "$PAIRS" = /* ]]
model=${1:?H or R}
[[ "$model" == H || "$model" == R ]]
revision=${2:-HEAD}
base=$(git rev-parse --show-toplevel)
sub=consciousness-research/lab/acute
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
cd "$base"
git rev-parse --verify "$revision^{commit}"
paths=( "$sub/*.py" "$sub/*.json" "$sub/*.tsv" )
for task in binding envelope channel; do
    paths+=( "$sub/outputs/$task/$model.*" "$sub/review/$task/$model" )
done
if git cat-file -e "$revision:$sub/outputs/channel/$model.hidden.csv" 2>/dev/null; then
    paths+=( "$sub/review/twostories/$model" "$sub/order_inputs/$model.npz" )
fi
git archive "$revision" -- "${paths[@]}" | tar -x -C "$tmp"
cd "$tmp/$sub"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for task in binding envelope channel; do
    csvs=( "outputs/$task/$model."*.csv "review/$task/$model/"*.csv )
    for f in "${csvs[@]}"; do
        mkdir -p "$tmp/reference/$(dirname "$f")"
        mv "$f" "$tmp/reference/$f"
    done
    packet=$task$model
    python "${task}_stats.py" "$model" export "$tmp/$packet"
    if [[ -n "${3:-}" ]]; then
        for p in "$tmp/$packet/"*.tsv; do cmp "$p" "$3/$packet/$(basename "$p")"; done
        for p in "$3/$packet/"*.tsv; do test -f "$tmp/$packet/$(basename "$p")"; done
    fi
    python "${task}_stats.py" "$model" score
    case "$task" in
        channel)
            python binary.py "$model"
            python bypass.py "$model"
            python variation.py "$model"
            python spelling.py "$model"
            if [[ -e "$tmp/reference/outputs/channel/$model.hidden.csv" ]]; then
                mv "order_inputs/$model.npz" "$tmp/source.npz"
                python order_inputs.py "$model"
                python - "$model" "$tmp/source.npz" <<'PYCODE'
import sys,numpy as np
a,b=[np.load(p) for p in ['order_inputs/'+sys.argv[1]+'.npz',sys.argv[2]]]
assert set(a)==set(b)
for k in a:assert np.array_equal(a[k],b[k]),k
PYCODE
                python twostories_stats.py "$model" export "$tmp/twostories$model"
                if [[ -n "${3:-}" ]]; then
                    diff -qr --exclude='*.txt' "$3/twostories$model" "$tmp/twostories$model"
                fi
                python diversity.py "$model"
                python hidden.py "$model"
            fi ;;
        binding)
            python binding_outcomes.py "$model"
            python referent.py "$model" ;;
    esac
    for f in "${csvs[@]}"; do
        cmp "$f" "$tmp/reference/$f"
        echo "PASS $f"
    done
done
