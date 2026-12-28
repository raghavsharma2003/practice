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
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,review/far,review/unsaid,outputs/far,outputs/unsaid,outputs/unsaid_replay} | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
python review/unsaid/unsaid_math.py
python review/unsaid/matched_ref.py
python review/unsaid/unsaid_audit.py
python test_unsaid.py
python unsaid_match.py test
python unsaid_again.py test
python review/unsaid/again_ref.py --test
python review/unsaid/verify.py --test
python review/unsaid/verify.py > "$work/reference.json"
mv H.unsaid.json R.unsaid.json "$work/"
for m in H R; do
    python unsaid_inputs.py freeze "$m" > "$work/loss"
    cmp "$work/loss" "review/unsaid/$m.loss.txt"
done
for m in H R;do
    cmp "$m.unsaid.json" "$work/$m.unsaid.json"
    for suffix in learn sign.unsaid sparse.unsaid;do
        for typ in npz environment.txt;do
            name=$m.$suffix.$typ
            cmp "outputs/unsaid/$name" "outputs/unsaid_replay/$name"
        done
    done
done
mv outputs/unsaid "$work/orig"
mv outputs/unsaid_replay outputs/unsaid
for m in H R;do
    python unsaid_tables.py "$m"
    python unsaid_match.py "$m"
    python unsaid_again.py "$m"
    python unsaid_format.py "$m"
    python review/unsaid/again_ref.py "$m" > "$work/again.csv"
    python unsaid_again_compare.py "$m" "$work/again.csv"
    for name in "$m".{games,panels,sampling,sampling_panels,again,again_panels,formats}.csv;do
        cmp "outputs/unsaid/$name" "$work/orig/$name"
        echo "PASS $name"
    done
done
python unsaid_compare.py "$work/reference.json"
