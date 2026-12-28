#!/bin/bash
# Isolated replay from the fresh, reordered data for both observers.
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision}
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,review/triad,review/evidence,outputs/triad_replay,outputs/reporting_replay,outputs/evidence,reporting_inputs,elicitation{1,2,3}.txt} | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mv outputs/evidence "$work/original"
mv outputs/triad_replay outputs/triad
mv outputs/reporting_replay outputs/reporting
python evidence_terms.py test
python - <<'PY'
from report_oracle import samples,write,ROOT
for m in 'HR':write(list(samples(m)),ROOT/f'{m}.contrasts.csv')
PY
python evidence_terms.py H R
for name in {H,R}.{curve,pairs}.csv;do
    cmp "outputs/evidence/$name" "$work/original/$name"
    echo "PASS $name"
done
