#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export USE_TF=0 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
: "${1:?pass fresh scratch directory}" "${2:?pass output directory}"
python fetch.py
for family in smol qwen; do
  python collect.py "$family" "$1"
  python score.py "$family" "$1" "$2"
done
python analyze.py "$2"
python sensitivity.py "$1" "$2"
python test_ceiling.py
