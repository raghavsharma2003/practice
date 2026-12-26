"""Resolve the dense advantage into four paired contrasts at a single fixed KL."""
import json,sys,time
from pathlib import Path
import torch
from model import inputs,load,run,release
from measure import Gauge
from validate_phase import validation,condense

def plans(spec):
    for factor in [1,.5]:
        rule=list(spec['rule'])
        rule[-1]*=factor
        yield rule,'dense',0
        seeds=spec['seeds']+(list(range(12001,12017)) if factor==1 else [])
        for seed in seeds:
            for label in ['units','reflect','dilute']:
                yield rule,label,seed
            if factor==1 and seed>=12001:yield rule,'noise',seed

def lengths(g,y):
    d=y.double()-g.clean
    d=d-(g.p*d).sum(1,keepdim=True)
    return (g.p*d.square()).sum(1)

def packet(g,y,dose):
    return dict(raw=condense(g,y,None),matched=condense(g,y,dose),
                norm2=lengths(g,y).tolist())

@torch.inference_mode()
def collect(m,spec,folder,device='cuda',limit=None):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    rows=validation(m)[:limit]
    _,b,eq=inputs(m,rows,device)
    assert all(eq)
    ref=run(load(m,0,device),m,b).cpu()
    release()
    model=load(m,1,device)
    with (folder/(m+'.reflect.txt')).open('x') as f:
        def emit(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows))
        for j in range(0,len(rows),192):
            data={k:x[j:j+192] for k,x in b.items()}
            clean=run(model,m,data)
            gauges=[Gauge(x.to(device),y) for x,y in zip(ref[j:j+192].split(64),clean.split(64),strict=True)]
            stash={}
            for rule,kind,seed in plans(spec):
                z=run(model,m,data,rule,None if kind=='dense' else kind,seed,offset=j)
                def store(label,tensor):
                    boxes=[packet(g,v,spec['dose']) for g,v in zip(gauges,tensor.split(64),strict=True)]
                    emit(dict(offset=j,rule=rule,arm=label,seed=seed,blocks=boxes))
                store(kind,z)
                if kind in ['units','reflect']:stash[kind]=z
                if kind=='dilute':
                    mid=(stash.pop('units').double()+stash.pop('reflect').double())*.5
                    store('mean',mid)
                    # norm of final displacement error relative to the locally diluted trajectory
                    residual=torch.cat([lengths(g,g.clean.double()+x-y) for g,x,y in
                            zip(gauges,mid.split(64),z.split(64),strict=True)])
                    emit(dict(offset=j,rule=rule,arm='residual',seed=seed,norm2=residual.tolist()))
                    del mid
                if kind=='dense' or kind=='dilute':
                    print('block',j,rule[-1],kind,seed,round(time.monotonic()-start,1),flush=True)
            assert not stash
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    collect(m,json.loads(Path('ROLLOUT.json').read_text())[m],Path(sys.argv[2]))
