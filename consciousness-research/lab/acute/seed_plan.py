"""A fixed new challenge set of masks on the retired questions."""
import json
from pathlib import Path

def plan(m):
    old=json.loads(Path('POINT.json').read_text())[m]
    band,kind=('early','branch') if m=='R' else ('middle','apart')
    cells=[dict(band=band,kind=kind,strength=a,window=w) for a,w in [(.38,'both'),(.48,'rest')]]
    # Never draw from the reference transfer seeds.
    seeds=list(range(40201,40265))
    assert not set(seeds).intersection([31415,92653,58979,19501,19502,19503])
    arms=[dict(control='lag_1',seed=0),dict(control='reverse_1',seed=0)]
    arms.extend(dict(control=k,seed=s) for s in seeds for k in ('sign_1','local_1','circle_1','lag_8'))
    return dict(**{k:old[k] for k in ('decisions','dose')},conditions=cells,arms=arms)

if __name__=='__main__':
    Path('SEED_PANEL.json').write_text(json.dumps({m:plan(m) for m in 'RH'},indent=2)+'\n')
