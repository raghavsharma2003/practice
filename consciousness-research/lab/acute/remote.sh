#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export PAIRS="${PAIRS:-/opt/models}"
mkdir -p "$PAIRS" /opt/outputs
echo "Preparing isolated environment"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
if ! python3 -m venv /opt/experiment; then
  apt-get update -qq
  DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv
  python3 -m venv /opt/experiment
fi
source /opt/experiment/bin/activate
export PIP_DISABLE_PIP_VERSION_CHECK=1
python -m pip install -q --no-cache-dir requests==2.34.2
: "${STUDY_MODEL:?use H for Gemma or R for Qwen}"
python ../after/weights.py "${STUDY_MODEL}1" &
fetch=$!
echo "Installing GPU PyTorch"
python -m pip install -q --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
grep -v '^torch==' ../boundary/requirements.txt >/opt/pinned.txt
python -m pip install -q --no-cache-dir -r /opt/pinned.txt
python -m pip freeze >/opt/outputs/environment.txt
python -c 'import torch,transformers; print(torch.__version__,transformers.__version__,torch.cuda.is_available());assert torch.cuda.is_available()'
wait "$fetch"
echo "Checkpoints verified"
python physical.py "$STUDY_MODEL" /opt/outputs
python return_run.py "$STUDY_MODEL" /opt/outputs
python splice.py "$STUDY_MODEL" /opt/outputs
