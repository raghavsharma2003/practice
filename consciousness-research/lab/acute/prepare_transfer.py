"""A lock builder. No forward passes, output data or selection allowed here."""
import json,sys
from pathlib import Path
from transitions_plan import UNIT,NOISE

SEEDS=[31415,92653,58979]

def entry(rule,dose):
    assert len(SEEDS)==len(set(SEEDS))==3 and set(SEEDS).isdisjoint(UNIT+NOISE)
    assert len({s%10000 for s in SEEDS})==3
    assert len(rule)==4
    return dict(rule=rule,dose=dose,seeds=SEEDS,forms=['plain','chat','directory'],bank='transfer')

if __name__=='__main__':
    target=Path(sys.argv[1])
    assert len(sys.argv)==6
    payload={m:entry(json.loads(rule),float(d)) for m,rule,d in
             [('H',sys.argv[2],sys.argv[3]),('R',sys.argv[4],sys.argv[5])]}
    with target.open('x') as f:print(json.dumps(payload,indent=2),file=f)
