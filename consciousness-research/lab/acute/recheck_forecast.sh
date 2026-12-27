#!/bin/bash
# Rebuild with the original data, or substitute every independently repeated record.
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer path}"
[[ "$PAIRS" = /* ]]
revision=${1:-HEAD}
mode=${2:-original}
[[ "$mode" = original || "$mode" = replay ]]
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$revision^{commit}"
extra=()
if [[ "$mode" = replay ]];then extra=("$lab/outputs/tangent_replay" "$lab/outputs/forecast_replay");fi
git archive "$revision" -- "$lab/*.py" "$lab/*.json" "$lab/*.tsv" "$lab/outputs/seed_panel" \
    "$lab/outputs/tangent" "$lab/outputs/forecast" "$lab/review/forecast" "${extra[@]}" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$work/original"
for f in outputs/tangent/*.csv review/forecast/{R,H}/*.csv;do
  mkdir -p "$work/original/$(dirname "$f")"
  mv "$f" "$work/original/$f"
done
if [[ "$mode" = replay ]];then
  for arm in tangent forecast;do
    python paired_replay.py "$arm" H R
    for f in outputs/"$arm"_replay/*.{npz,gz,environment.txt};do
      if [[ -f "$f" ]];then cp "$f" "outputs/$arm/";fi
    done
  done
fi
for m in R H;do
  python tangent_stats.py "$m"
  python forecast_stats.py "$m" score
  python common_forecast.py "$m"
done
for f in outputs/tangent/*.csv review/forecast/{R,H}/*.csv;do
  cmp "$f" "$work/original/$f"
  echo "PASS $f"
done
test "$(find "$work/original" -name '*.csv'|wc -l)" -eq 12
