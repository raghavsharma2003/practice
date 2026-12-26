"""Dose calibration within the previously chosen interviews, with six control draws."""
import sys
from pathlib import Path
from physical import prepare
from physical_plan import plan
from late import late
from rowdose import collect

OLD=(19501,19502,19503)
NEW=(71321,71322,71323)

def envelope(m):
    spec=late() if m=='R' else plan('H')
    template=spec['arms'][0]
    assert template['control']=='lag_1' and {r['seed'] for r in spec['arms'][1:]}==set(OLD)
    spec['arms']=[template,dict(template,control='reverse_1')]+[
        dict(template,control=g,seed=s)
        for g in ('sign_1','local_1','circle_1','lag_8') for s in OLD+NEW]
    spec.pop('grid')
    spec.update(ceiling=.9,refine=10,calibration=[])
    return spec

if __name__=='__main__':
    m=sys.argv[1]
    spec=envelope(dict(q='R',g='H').get(m,m))
    if len(sys.argv)==2:
        _,_,rows,_=prepare(m,spec)
        print(m,len(rows),len(spec['arms']),spec['arms'][0])
    elif m in 'gq':
        spec.update(indices=spec['indices'][:2],length=4,steps=3,refine=2,arms=spec['arms'][:4])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
