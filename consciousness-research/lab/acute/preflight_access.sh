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
mkdir "$work/chat"
for m in H R;do ln -s "$PAIRS/${m}1" "$work/chat/${m}1";done
export PAIRS="$work/chat"
for rev in 2f96027 8f6c388;do
    git rev-parse --verify "$rev^{commit}"
    mkdir "$work/$rev"
    git archive "$rev" -- "${paths[@]}" | tar -x -C "$work/$rev"
    (
        cd "$work/$rev/$lab/acute"
        [[ ! -d outputs ]]
        bash -n remote.sh
        if [[ $rev == 2f96027 ]];then
            python - <<'PY'
from reason import tokenizer,letters,prepare
from reason_inputs import partition,SHARDS,ordinary
for m,mode in [('R','native'),('R','shared'),('H','shared')]:
    t=tokenizer(m,1)
    assert len(letters(t))==2
    n=0
    for k in range(SHARDS[mode][m]):
        s=partition(m,mode,k)
        a=ordinary(t,' word')[0]
        data=prepare(t,s,lambda tag,rows:[[a]*s['limit'] for _ in rows])
        n+=sum(map(len,data.values()))
    assert n=={('R','native'):10464,('R','shared'):20928,('H','shared'):85824}[m,mode]
    print('PASS',m,mode,n,flush=True)
PY
        else
            python -c 'import quote_run'
            python quote_inputs.py check H R
        fi
    )
done
