#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
: "${1:?fresh scratch dir}" "${2:?new output dir}"
mkdir -p "$2"
python download.py g0 g1 q0 q1
python bank.py
for model in g q; do
    python run.py "$model" "$1"
    python evaluate.py "$model" "$1" "$2"
    python validate.py "$model" "$1" "$2"
done
python verify_lock.py "$2"
