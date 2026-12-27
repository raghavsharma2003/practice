#!/bin/bash
set -euo pipefail
: "${PAIRS:?absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,review/lineage,outputs/relay,outputs/lineage,outputs/lineage_replay} | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python review/lineage/mathcheck.py
python review/lineage/onecheck.py --data
PYTHONPATH=. python review/lineage/kernel.py
python test_lineage_exchange.py
python lineage_stats.py test
python lineage_single.py
python review/lineage/infer.py "$work/inferred.csv"
for m in H R; do
    for seed in 912301 912302 912303; do
        for arg in '64 01' '64 23' '8 0123' '1 0123'; do
            read -r length streams <<< "$arg"
            python lineage_stats.py replay "$m" "$seed" "$length" "$streams"
        done
    done
done
mv outputs/lineage "$work/original"
mv outputs/lineage_replay outputs/lineage
rm outputs/lineage/*.csv
python lineage_stats.py score H R
python lineage_stats.py compare "$work/inferred.csv"
for file in {H,R}.{accuracy,streams,single}.csv; do
    cmp outputs/lineage/"$file" "$work/original/$file"
    echo "PASS $file"
done
