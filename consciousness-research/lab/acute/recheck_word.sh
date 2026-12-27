#!/bin/bash
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer path}"
[[ "$PAIRS" = /* ]]
revision=${1:-HEAD}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$revision^{commit}"
git archive "$revision" -- "$lab/*.py" "$lab/*.json" "$lab/*.tsv" "$lab/outputs/transfer_replay" \
    "$lab/review/transfer" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mv outputs/transfer_replay outputs/transfer
for m in H R;do
    mv review/transfer/"$m"/cross.csv "$work/$m.csv"
    python packet_check.py "$m"
    python cross_token.py "$m"
    cmp "$work/$m.csv" review/transfer/"$m"/cross.csv
    echo "PASS repeated data $m"
done
