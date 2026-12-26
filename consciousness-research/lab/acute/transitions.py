"""A fixed, sparse-control-heavy test of phasic versus sustained MLP recruitment."""
from pathlib import Path
import sys,time,json
import torch
from model import inputs,load,release,run
from measure import Gauge
from validate_phase import condense
from interviews import pairs,validate
from transitions_plan import rules,arms,DOSES

@torch.inference_mode()
def matrix(m,folder,device='cuda'):
    start=time.monotonic()
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=list(pairs(m))
    t,b,eq=inputs(m,rows,device)
    assert all(eq)
    validate(t,rows)
    ref=run(load(m,0,device),m,b).cpu()
    release()
    model=load(m,1,device)
    with (folder/(m+'.events.txt')).open('x') as f:
        def save(obj):print(json.dumps(obj,separators=(',',':'),allow_nan=False),file=f,flush=True)
        save(dict(model=m,rows=rows,base=ref.argmax(1).tolist()))
        for j in range(0,len(rows),256):
            pack={k:v[j:j+256] for k,v in b.items()}
            c=run(model,m,pack)
            save(dict(clean=c.argmax(1).tolist(),offset=j))
            gs=[Gauge(x.to(device),y) for x,y in zip(ref[j:j+256].split(64),c.split(64),strict=True)]
            for k,rule in enumerate(rules(m)):
                for name,kind,seed in arms():
                    z=run(model,m,pack,rule,kind,seed,offset=j)
                    data=dict(rule=rule,arm=name,offset=j)
                    for dose in [None,*DOSES]:
                        batch=[condense(g,v,dose) for g,v in zip(gs,z.split(64),strict=True)]
                        data[str(dose)]={key:sum((r[key] for r in batch),[]) for key in
                                         ['gain','h2','kl','changed','alpha']}
                    save(data)
                print(j,k,rule,round(time.monotonic()-start,1),flush=True)
        save(dict(complete=True))

if __name__=='__main__':matrix(sys.argv[1],Path(sys.argv[2]))
