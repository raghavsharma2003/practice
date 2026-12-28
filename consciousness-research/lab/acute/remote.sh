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
# Explicit labels only. Never start a second task on the worker.
case "$STUDY_MODEL" in H) family=agem ;; R) family=aqwen ;; *) exit 2 ;; esac
IFS=- read -r who job part trial other <<< "${STUDY_LABEL:?see DELIBERATION.md or QUOTING.md}"
[[ "$who" == "$family" && -z "$other" ]]
extra=()
case "$trial" in original) ;; reverse) extra=(reverse) ;; *) exit 2 ;; esac
if [[ "$job" == quote ]];then
    [[ "$part" == sign || "$part" == sparse ]]
    exec python quote_run.py "$STUDY_MODEL" "$part" /opt/outputs "${extra[@]}"
fi
[[ "$job" == think ]]
[[ "$part" =~ ^[ns][0-9][0-9]$ ]]
case "${part:0:1}" in
    s) mode=shared ;;
    n) mode=native ;;
esac
python reason.py "$STUDY_MODEL" "$mode" "${part:1:2}" /opt/outputs "${extra[@]}"
