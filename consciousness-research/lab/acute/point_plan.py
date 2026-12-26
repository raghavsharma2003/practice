"""Fix a shared neutral prefix up to where the two clean models disagree."""
from pathlib import Path
from check_rollout import read
import json
from fork_plan import SEEDS

def select(m):
    rows,p=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    indices=json.loads(Path('COHORT.json').read_text())[m]['eligible']
    out=[]
    for i in indices:
        x,y=p['clean']['ids'][i],p['base']['ids'][i]
        k=next(j for j,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v)
        assert x[:k]==y[:k]
        out.append(dict(index=i,shared=x[:k],clean=x[k],base=y[k]))
    return out

def conditions():
    for band,kind in [('early','branch'),('early','gate'),('early','gate/weaker'),
                      ('middle','apart'),('middle','apart/weaker'),('late','apart'),
                      ('all','branch'),('middle','damp')]:
        for strength in (.26,.48):
            for window in ('first','rest','both'):
                yield dict(band=band,kind=kind,strength=strength,window=window)

def arms():
    for part in (1,8):
        seeds=[0] if part==1 else SEEDS
        for family in ('lag','reverse','sign','local','circle'):
            for seed in seeds if family in ('lag','reverse') else SEEDS:
                yield dict(control=family+'_'+str(part),seed=seed)

if __name__=='__main__':
    data={m:dict(decisions=select(m),conditions=list(conditions()),arms=list(arms()),dose=.15) for m in 'RH'}
    for m,d in data.items():print(m,len(d['decisions']),len(d['conditions'])*len(d['arms']))
    Path('POINT.json').write_text(json.dumps(data,indent=2)+'\n')
