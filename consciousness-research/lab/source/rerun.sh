#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
: "${1:?empty scratch directory}" "${2:?results directory}"
mkdir -p "$2"
python ../boundary/download.py g0 g1 q0 q1
python worlds.py
for m in g q; do
    python collect.py "$m" "$1"
    python analyze.py "$m" "$1" "$2"
    python audit.py "$m" "$1" "$2"
    python replay.py "$m" "$1" "$2"
done
