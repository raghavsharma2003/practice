#!/bin/bash
# Run one experiment at the revision recorded in STATE.md. No AWS account required.
set -euo pipefail
case "${1:-}" in
    sign) revision=1cf2aec; checkpoints=(G1 Q1); runner=run_sign.sh ;;
    scope) revision=801a038; checkpoints=(G1 Q1 g1 q1 G0 Q0); runner=run_scope.sh ;;
    owner) revision=b7d59e6; checkpoints=(G1 Q1); runner=run_owner.sh ;;
    alias) revision=bb30d1f; checkpoints=(G1 Q1); runner=run_alias.sh ;;
    binding) revision=107b413; checkpoints=(G1 Q1); runner=run_bind.sh ;;
    ordinary) revision=b87eaff; checkpoints=(G1 Q1); runner=run_opponent.sh ;;
    reversal) revision=20dce1a; checkpoints=(g1 q1 G1 Q1); runner=run_reversal.sh ;;
    *) echo "usage: $0 {sign|scope|owner|alias|binding|ordinary|reversal} NEW_DIRECTORY" >&2; exit 2 ;;
esac
test "$#" = 2
mkdir -- "$2"
work="$(realpath -- "$2")"
repo="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
git -C "$repo" archive "$revision" consciousness-research/lab consciousness-research/pilot/data/wikitext2_test.txt | tar xf - -C "$work"
cd "$work/consciousness-research/lab/after"
export PAIRS="${PAIRS:-$work/checkpoints}"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python3.12 -m venv "$work/venv"
source "$work/venv/bin/activate"
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
grep -v '^torch==' ../boundary/requirements.txt > "$work/pinned.txt"
python -m pip install -r "$work/pinned.txt"
python -m pip freeze > "$work/environment.txt"
mkdir "$work/results"
python weights.py "${checkpoints[@]}"
# Relocate the worker output path. The existing Python sources are unmodified.
export NEW_RESULTS_DIR="$work/results"
sed 's|"/opt/outputs|"$NEW_RESULTS_DIR|g;s|/opt/outputs|"$NEW_RESULTS_DIR"|g' "$runner" > local_runner.sh
bash local_runner.sh
