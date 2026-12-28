#!/bin/bash
set -euo pipefail
: "${PAIRS:?absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision with original and reverse runs}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,elicitation{1,2,3}.txt,review/quote,outputs/far,outputs/unsaid_replay,outputs/quote,outputs/quote_replay} | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mv outputs/unsaid_replay outputs/unsaid
python review/quote/independent.py --test
python quote_score.py test
mv H.quote.json R.quote.json "$work/"
python quote_inputs.py freeze H R
for m in H R;do
    cmp "$m.quote.json" "$work/$m.quote.json"
    for g in sign sparse; do
        for ext in npz environment.txt; do
            cmp outputs/{quote,quote_replay}/"$m.$g.quote.$ext"
        done
    done
done
mv outputs/quote "$work/first"
mv outputs/quote_replay outputs/quote
for m in H R; do
    python quote_score.py "$m"
    python review/quote/independent.py "$m" > "$work/independent.csv"
    python quote_score.py compare "$m" "$work/independent.csv"
    for f in "$m".quote.{games,panels}.csv;do
        cmp "outputs/quote/$f" "$work/first/$f"
        echo "PASS $f"
    done
done
