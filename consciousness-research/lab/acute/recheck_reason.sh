#!/bin/bash
# Rebuild from the second run. Optional shared/native selection.
set -euo pipefail
: "${PAIRS:?absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision}
mode=${2:?shared or native}
case $mode in
    native) models=(R) ;;
    shared) models=(H R) ;;
    *) exit 2 ;;
esac
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
git archive "$rev" -- "$lab/"{*.py,*.json,*.tsv,review/triad,review/reason,outputs/triad_replay,outputs/reporting_replay,outputs/reason,outputs/reason_replay,reporting_inputs,elicitation{1,2,3}.txt} | tar -xf - -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mv outputs/triad_replay outputs/triad
mv outputs/reporting_replay outputs/reporting
mv reporting_inputs "$work/inputs"
python test_reason_stats.py
python review/reason/decision_ref.py
python review/reason/think_read.py --test
for m in "${models[@]}"; do
    python reporting_stats.py "$m" export
    cmp "$work/inputs/$m.json" "reporting_inputs/$m.json"
    python - "$m" "$mode" <<'PY'
import sys
from reason_stats import SHARDS,replay
m,mode=sys.argv[1:]
for i in range(SHARDS[mode][m]):replay(m,mode,i)
PY
done
mv outputs/reason "$work/first"
mv outputs/reason_replay outputs/reason
for m in "${models[@]}"; do
    python reason_stats.py score "$m" "$mode"
    python review/reason/think_read.py "$m" "$mode" "$work/check.csv" --source original
    python reason_compare.py "$m" "$mode" "$work/check.csv"
    for x in pairs summary differences;do
        name="$m.$mode.$x.csv"
        cmp "$work/first/$name" "outputs/reason/$name"
        echo "PASS $name"
    done
done
