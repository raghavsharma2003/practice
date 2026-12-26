"""New masks and questions not used in the gradient. Never condition on a forecast."""
import json,sys
from pathlib import Path
from tangent import NEW
from broad import prepare,collect
from validate_phase import validation

def study(m):
    spec=json.loads(Path('BROAD.json').read_text())[m]
    spec['indices']=[4*j+2*((j%8)//4) for j in range(192) if j%8 in (0,4)]
    full=spec['arms'][0]
    assert full['control']=='lag_1' and full['rule'][-1]==.38
    spec['arms']=spec['arms'][:2]+[dict(full,control=c,seed=s) for c in ['sign_1','lag_8'] for s in NEW]
    return spec

def verify(m):
    spec=study(m)
    _,rows,_=prepare(m,spec)
    q={v['question'] for v in rows}
    assert len(q)==48 and len(rows)==96 and not q&{v['question'] for v in validation(m)}
    assert len({z['person'] for z in rows})==3
    assert len(set(z['block'] for z in rows))==24
    assert [z['opening'] for z in rows[::2]]==['I','Well, I']*24
    print(m,len(rows),len(spec['arms']))
    return spec

if __name__=='__main__':
    m=sys.argv[1]
    spec=verify(m)
    if len(sys.argv)==3:collect(m,spec,Path(sys.argv[2]))
