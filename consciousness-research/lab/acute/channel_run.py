"""Free and directly solicited evidence about the role, from an identical prefill."""
from pathlib import Path
import sys
from rowdose import collect,digest,prepare
from channel import SEEDS
from paired_events import plan

def protocol(m):
    return dict(plan(dict(g='H',q='R').get(m,m)),samplers=SEEDS,horizon=16)

if __name__=='__main__':
    m=sys.argv[1]
    spec=protocol(m)
    if len(sys.argv)==2:
        t,_,rows,scripts=prepare(m,spec)
        print(m,len(rows),max(sum(map(len,x))+2 for x in scripts))
    elif m in 'gq':
        p=Path(sys.argv[2])
        spec.update(indices=[0,2],steps=3,length=4,horizon=4,refine=2,arms=spec['arms'][:2])
        collect(m,spec,p,'cpu')
        measures={}
        r,a,h,w,d=digest(p/(m+'.rowdose.txt'),m,dev=True,observations=measures)
        print(m,len(a),[(k,v[0]['first'].tolist()) for k,v in measures.items()])
    else:collect(m,spec,Path(sys.argv[2]))
