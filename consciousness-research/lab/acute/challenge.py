"""Compare screened rules on identical development data including counterfactual donors."""
import time,json,sys
from pathlib import Path
import torch
from items import develop
from measure import Gauge,scale
from model import inputs,load,run,release
from archive import compact,crossed
from ability import tasks,check,report,scores

def arms():
    yield None,0
    for seed in [23,67,203]:
        for control in ['units','noise']:yield control,seed

@torch.inference_mode()
def main(m,settings,folder,device='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=list(develop(m))
    t,b,eq=inputs(m,rows,device)
    assert all(eq)
    base=run(load(m,0,device),m,b)
    release()
    model=load(m,1,device)
    clean=run(model,m,b)
    g=Gauge(base,clean)
    start=time.monotonic()
    abilities={}
    with (folder/(m+'.challenge.txt')).open('x') as f:
        def save(v):print(json.dumps(v,allow_nan=False),file=f,flush=True)
        save(dict(model=m,rows=rows,base=base.argmax(1).tolist(),chat=clean.argmax(1).tolist(),
             start=g.start.tolist(),bound=g.bound.tolist(),h2=(1-g.bc).tolist()))
        for style in ['plain','chat']:
            items=list(tasks(m,style))
            check(t,items)
            _,v,_=inputs(m,items,device)
            for swap in [False,True]:
                u=report(model,m,v,items,swap=swap)
                abilities[style,swap]=(v,items,u)
                save(dict(style=style,swap=swap,items=items,original=scores(u,items,swap)))
        for rule in settings:
            for control,seed in arms():
                z=run(model,m,b,rule,control,seed)
                data=dict(rule=rule,control=control,seed=seed,raw=compact(g,z,None))
                for d in [.03,.15]:
                    data[str(d)]=compact(g,z,d)
                    data['cross'+str(d)]=compact(g,crossed(g,z),d)
                # Capability gate concerns the candidate. Independently test control damage on confirmation.
                data['ability']=[]
                if control is None:
                    for (style,swap),(v,items,u) in abilities.items():
                        q=report(model,m,v,items,rule,swap=swap)
                        test=dict(style=style,swap=swap,raw=scores(q,items,swap))
                        for d in [.03,.15]:
                            w,a=scale(u,q,d)
                            test[str(d)]=dict(**scores(w,items,swap),alpha=a.tolist())
                        data['ability'].append(test)
                save(data)
                print(rule,control,seed,round(time.monotonic()-start,2),flush=True)
        save(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    main(m,json.loads(Path('CHALLENGE.json').read_text())[m],Path(sys.argv[2]))
