#!/bin/bash
# Rebuild tables from fresh worker output in a clean Git export. Original tables
# are moved away before scoring. No working tree labels or data are consulted.
set -euo pipefail
: "${PAIRS:?set PAIRS to an absolute tokenizer directory}"
[[ "$PAIRS" = /* ]]
rev=${1:?revision}
case "${2:?stage}" in
    origins) studies=() ; extra=(outputs/transfer review/transfer) ;;
    reporting) studies=(triad incremental reporting) ; extra=(review/triad review/reporting incremental_inputs reporting_inputs elicitation{1,2,3}.txt) ;;
    control) studies=(relay recurrence control) ; extra=(outputs/transfer review/transfer review/relay review/recurrence review/control control_inputs) ;;
    recurrence) studies=(relay recurrence) ; extra=(outputs/transfer review/transfer review/relay review/recurrence) ;;
    triad) studies=(triad) ; extra=(review/triad) ;;
    relay) studies=(relay) ; extra=(outputs/transfer review/transfer review/relay outputs/{H,R}.attribution_overlap.csv outputs/branch_match.csv) ;;
    unseeded) studies=(unseeded) ; extra=(review/unseeded) ;;
    incremental) studies=(triad incremental) ; extra=(review/triad incremental_inputs) ;;
    stranger) studies=(triad stranger) ; extra=(review/triad) ;;
    far) studies=(far_predict far) ; extra=(outputs/tangent review/far) ;;
    *) exit 2 ;;
esac
lab=consciousness-research/lab/acute
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
cd "$(git rev-parse --show-toplevel)"
git rev-parse --verify "$rev^{commit}"
paths=("$lab/*.py" "$lab/*.tsv" "$lab/*.json")
for d in "${extra[@]}"; do paths+=("$lab/$d"); done
for d in "${studies[@]}"; do paths+=("$lab/outputs/$d" "$lab/outputs/${d}_replay"); done
git archive "$rev" -- "${paths[@]}" | tar -x -C "$work"
cd "$work/$lab"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
mkdir "$work/original"
if [[ "$2" == relay || "$2" == recurrence || "$2" == control || "$2" == origins ]]; then
    mv relay_inputs.json "$work/original/"
    python relay_inputs.py
    cmp relay_inputs.json "$work/original/relay_inputs.json"
    echo "PASS original reply pairs"
fi
shopt -s nullglob
for d in "${studies[@]}"; do
    case "$d" in
        triad)
            for m in H R; do python triad_replay.py "$m"; done
            files=(outputs/triad/*.csv)
            expected=8 ;;
        relay)
            for m in H R; do
                for seed in 912301 912302 912303; do python relay_stats.py "$m" replay "$seed"; done
            done
            files=(outputs/relay/*.csv)
            expected=8
            if [[ "$2" == relay ]]; then
                files+=(outputs/{H,R}.attribution_overlap.csv outputs/branch_match.csv)
                expected=11
            fi ;;
        unseeded)
            for m in H R; do
                for seed in 823201 823202 823203; do
                    for k in a b; do python unseeded_stats.py replay "$m" "$seed" "$k"; done
                done
            done
            files=(outputs/unseeded/*.csv)
            expected=2 ;;
        reporting)
            for m in H R; do python reporting_stats.py "$m" replay; done
            files=(outputs/reporting/*.csv)
            expected=8 ;;
        control)
            for m in H R; do
                for seed in 912301 912302 912303; do python control_stats.py replay "$m" "$seed"; done
            done
            files=(outputs/control/*.csv outputs/control/*.jsonl)
            expected=4 ;;
        recurrence)
            for m in H R; do
                for seed in 912301 912302 912303; do
                    for k in 1 8; do python recurrence_stats.py "$m" replay "$seed" "$k"; done
                done
            done
            files=(outputs/recurrence/*.csv outputs/recurrence/*.jsonl)
            expected=14 ;;
        incremental)
            python paired_replay.py incremental H R
            files=(outputs/incremental/*.csv)
            expected=4 ;;
        stranger)
            python paired_replay.py stranger H R
            files=(outputs/stranger/transfer.csv)
            expected=1 ;;
        far_predict)
            python paired_replay.py far_predict H R
            files=(outputs/far_predict/*.csv)
            expected=2 ;;
        far)
            python far_replay.py H R
            files=(review/far/{H,R}/*.csv)
            expected=6 ;;
    esac
    [[ ${#files[@]} -eq "$expected" ]]
    for f in "${files[@]}"; do
        mkdir -p "$work/original/$(dirname "$f")"
        mv "$f" "$work/original/$f"
    done
    # Eliminate the original records entirely in this isolated directory.
    rm -r -- "outputs/$d"
    mv "outputs/${d}_replay" "outputs/$d"
    rm -f -- outputs/"$d"/*.csv
    case "$d" in
        control)
            for m in H R; do python control_stats.py score "$m"; done ;;
        unseeded)
            for m in H R; do
                for k in plain question; do
                    python unseeded_stats.py export "$m" "$k" "$work/$k$m"
                    flag=rebuild
                    if [[ "$k" == question ]]; then flag=rebuild_question; fi
                    python bind_votes.py "$flag" "$work/$k$m" "review/unseeded/$m/$k"
                done
            done
            python unseeded_stats.py score ;;
        reporting)
            mv reporting_inputs "$work/original/"
            for m in H R; do
                python reporting_stats.py "$m" export
                cmp "reporting_inputs/$m.json" "$work/original/reporting_inputs/$m.json"
                python reporting_stats.py "$m" score
                python reporting_stats.py "$m" stepwise
                python report_oracle.py "$m" score
                python report_oracle.py "$m" verify
            done ;;
        stranger)
            mv stranger_inputs.json "$work/original/"
            python stranger_stats.py export
            cmp stranger_inputs.json "$work/original/stranger_inputs.json"
            python stranger_stats.py score ;;
        far_predict)
            for m in H R; do python far_predict.py "$m" table; done ;;
        *)
            if [[ "$d" == triad || "$d" == far ]]; then python stop_audit.py "$d"; fi
            for m in H R; do
                if [[ "$d" != incremental ]]; then
                    python "${d}_stats.py" "$m" export "$work/$d$m" > "$work/$d$m.log"
                    python bind_votes.py rebuild "$work/$d$m" "review/$d/$m"
                fi
                python "${d}_stats.py" "$m" score
                if [[ "$d" == recurrence ]]; then python commute_stats.py "$m"; fi
                if [[ "$d" == far ]]; then
                    python far_rates.py "$m"
                    python review/far/referee.py "$m" --packets "$work/$d$m" --votes "review/far/$m" --compare
                    python review/far/disputes.py "$m" --packets "$work/$d$m" > "$work/$m.adverse.json"
                    python far_compare.py "$work/$m.adverse.json"
                fi
            done ;;
    esac
    if [[ "$2" == relay ]]; then
        for m in H R; do python attribution_overlap.py "$m"; done
        python branch_match.py outputs/relay outputs/branch_match.csv
    fi
    for f in "${files[@]}"; do
        cmp "$f" "$work/original/$f"
        echo "PASS $f"
    done
done
