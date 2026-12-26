#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
: "${1:?original scratch directory from rerun.sh}" "${2:?its output directory}"
for m in g q; do
    python timing.py "$m" "$1" "$2"
    python free.py "$m" "$2"
    python chain.py "$m" "$2"
    python carrier.py "$m" "$2"
done
