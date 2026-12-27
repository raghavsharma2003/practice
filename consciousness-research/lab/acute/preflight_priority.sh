#!/bin/bash
# Local input audit only. No AWS interface, network calls, generation or model loads.
set -euo pipefail
: "${PAIRS:?set PAIRS to the parent directory of the four tokenizers}"
[[ $PAIRS == /* ]]
script=$(realpath "$0")
repo=$(git rev-parse --show-toplevel)
cd "$repo"
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
lab=consciousness-research/lab
paths=("$lab"/{acute,after,boundary} consciousness-research/pilot/data/wikitext2_test.txt
       "$lab"/{ceiling,score,role,ability,screen,collect,fetch}.py)
for folder in acute after boundary;do paths+=(":(exclude)$lab/$folder/outputs");done
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
for stage in unsaid unseeded passage;do
    case "$stage" in
        unsaid) rev=2cd9884 ;;
        unseeded) rev=8d2a156 ;;
        passage) rev=4853abc ;;
    esac
    echo "$stage $(git rev-parse --verify "$rev^{commit}")"
    mkdir -p "$work/$stage"
    git archive "$rev" -- "${paths[@]}" | tar -x -C "$work/$stage"
    (
        cd "$work/$stage/$lab/acute"
        [[ ! -d outputs ]]
        bash -n remote.sh
        # Mask all files not supplied to the particular worker.
        for mode in chat train;do
            if [[ $mode == train && $stage != unsaid ]]; then continue;fi
            only="$work/$stage/$mode"
            mkdir -p "$only"
            for m in H R;do
                ln -s "$PAIRS/${m}1" "$only/${m}1"
                if [[ $mode == train ]];then ln -s "$PAIRS/${m}0" "$only/${m}0";fi
            done
            PAIRS="$only" python - "$stage" "$mode" <"$(dirname "$script")/preflight_priority.py"
        done
    )
done
