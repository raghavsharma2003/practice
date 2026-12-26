"""Fixed first joint free-response matrix. No selection from answers under intervention."""
import json
from pathlib import Path

LEVELS=[.10,.22,.38,.60]
SEEDS=[19501,19502,19503]

def grid(m):
    band,op={'R':('early','branch'),'H':('middle','apart')}[m]
    def arm(amount,control,seed=0):
        return dict(rule=['phase',band,op,amount],seed=seed,control=control,withdraw=4)
    for amount in LEVELS:
        yield arm(amount,None)
        for seed in SEEDS:
            for group in ['lag','sign','gauss']:
                yield arm(amount,group+'_8',seed)
            if amount in (.22,.38):yield arm(amount,'reverse_8',seed)
    for denominator in [2,32]:
        for seed in SEEDS:yield arm(.38,'lag_'+str(denominator),seed)

if __name__=='__main__':
    bank=json.loads(Path('COHORT.json').read_text())
    plan={m:dict(indices=bank[m]['pilot'],length=40,dose=.15,arms=list(grid(m))) for m in 'RH'}
    for m in plan:assert len(plan[m]['arms'])==52
    Path('FORK.json').write_text(json.dumps(plan,indent=2)+'\n')
