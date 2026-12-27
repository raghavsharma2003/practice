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
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,review/transfer,review/passage,outputs/transfer,outputs/passage,outputs/passage_replay} consciousness-research/pilot/data/wikitext2_test.txt | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python test_passage_rotate.py
python test_passage_spaces.py
python review/passage/cancel.py
python review/passage/kernel.py
python review/passage/kernel.py --stress
python review/passage/review.py --test
python review/passage/review.py >"$work/independent.json"
python passage_stats.py test
python test_passage_compare.py
mv H.passage.json R.passage.json "$work/"
python passage_inputs.py
for m in H R;do
    cmp "$m.passage.json" "$work/$m.passage.json"
done
python - <<'PY'
from passage_stats import replay,SEEDS
for m in 'HR':
    for s in SEEDS:
        for kind in ('passage','steps'):replay(m,s,kind)
PY
mv outputs/passage "$work/original"
mv outputs/passage_replay outputs/passage
rm outputs/passage/*.csv
python passage_stats.py score H R
for file in {H,R}.{rates,tests,account}.csv; do
    cmp outputs/passage/"$file" "$work/original/$file"
    echo "PASS $file"
done
python compare_passage.py "$work/independent.json"
