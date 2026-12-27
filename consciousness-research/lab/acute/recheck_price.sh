#!/bin/bash
# Recreate the two analyses on fresh price and transfer tapes in a clean archive.
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
revision=${1:?revision}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$revision^{commit}"
git archive "$revision" -- "$lab/*.py" "$lab/*.json" "$lab/*.tsv" \
    "$lab/outputs/transfer_replay" "$lab/review/transfer" "$lab/review/price" \
    "$lab/outputs/price" "$lab/outputs/price_replay" "$lab/price_inputs" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python paired_replay.py price H R
for m in H R;do python price_edges.py audit "$m"; done
mv outputs/transfer_replay outputs/transfer
mv outputs/price "$work/original"
mv outputs/price_replay outputs/price
python price_ties.py H R
for m in H R;do
    python price_stats.py "$m" score
    cmp "$work/original/$m.prices.csv" "outputs/price/$m.prices.csv"
    echo "PASS $m original tables"
    python price_stats.py "$m" ballots "$work/$m.json"
done
python review/price/audit.py "$work"
python reconcile_price.py "$work"
