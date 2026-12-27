#!/bin/bash
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer path}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
git archive "$rev" -- "$lab/*.py" "$lab/*.json" "$lab/*.tsv" "$lab/outputs/relay_replay" \
    "$lab/review/relay" "$lab/outputs/branch_match.csv" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mv outputs/branch_match.csv "$work/original.csv"
python branch_match.py outputs/relay_replay outputs/branch_match.csv
cmp "$work/original.csv" outputs/branch_match.csv
python review/relay/match.py "$work/independent.csv"
python branch_match.py compare "$work/independent.csv"
