"""Fixed development matrix. Use only retired interview items."""
from pathlib import Path
from itertools import product
import json,sys,time
import torch
from model import load,inputs,release,run
from interviews import pairs,validate
from measure import Gauge
from archive import compact
from held import arms

def recipes():
    for band,op,gain in product(['early','middle','body','late','all'],
                                 ['gate','branch','product','together','apart','apart_tangent','damp'],[.1,-.1]):
        yield ['phase',band,op,gain]

def subset(m):
    return [r for r in pairs(m) if r['id']%8 in [0,4]]

@torch.inference_mode()
def matrix(m,folder,name='timing'):
    if name=='windows':
        from windows import windows
        rules=windows(m)
    else:
        assert name=='timing'
        rules=recipes()
    start=time.monotonic()
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=subset(m)
    t,b,eq=inputs(m,rows,'cuda')
    assert all(eq)
    validate(t,rows,192)
    ref=run(load(m,0,'cuda'),m,b)
    release()
    model=load(m,1,'cuda')
    c=run(model,m,b)
    # Chunk the KL solver separately from the forward pass.
    gauges=[Gauge(x,y) for x,y in zip(ref.split(64),c.split(64))]
    with (folder/(m+'.'+name+'.txt')).open('x') as f:
        def save(obj):print(json.dumps(obj,separators=(',',':'),allow_nan=False),file=f,flush=True)
        save(dict(model=m,rows=rows,chat=c.argmax(1).tolist(),base=ref.argmax(1).tolist()))
        for j,rule in enumerate(rules):
            for arm,kind,seed in arms([37,173,5077]):
                z=run(model,m,b,rule,kind,seed)
                out=dict(arm=arm,rule=rule)
                for dose in [None,.03,.15]:
                    parts=[compact(g,v,dose) for g,v in zip(gauges,z.split(64))]
                    out[str(dose)]={k:sum((packet[k] for packet in parts),[]) for k in
                         ['gain','h2','winner','changed','kl','alpha']}
                save(out)
            print('finished',j,*rule,'total',round(time.monotonic()-start,1),flush=True)
        save(dict(complete=True))

if __name__=='__main__':matrix(sys.argv[1],Path(sys.argv[2]),*sys.argv[3:])
