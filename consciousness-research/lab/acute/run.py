"""Large pair development matrix. Single pass per rule, same text across all runs."""
import time,json,sys
from pathlib import Path
import torch
from items import develop
from operators import rules
from measure import scale,Gauge
from model import inputs,load,run,release

def arrays(d):return {k:v.tolist() for k,v in d.items()}

@torch.inference_mode()
def main(m,folder,device='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=list(develop(m))
    t,b,eq=inputs(m,rows,device)
    ids=b['input_ids']
    assert ((ids[::2]!=ids[1::2]).sum(1)==1).all()
    assert (b['attention_mask'][::2]==b['attention_mask'][1::2]).all()
    base=run(load(m,0,device),m,b)
    release()
    print('base',base.shape,flush=True)
    model=load(m,1,device)
    clean=run(model,m,b)
    g=Gauge(base,clean)
    def tops(z):return [t.decode([j]) for j in z.argmax(1).tolist()]
    start=time.monotonic()
    with (folder/(m+'.screen.txt')).open('x') as f:
        def save(v):print(json.dumps(v,allow_nan=False),file=f,flush=True)
        save(dict(model=m,rows=rows,base_encoding=eq,base=tops(base),chat=tops(clean),
            **arrays(dict(start=g.start,bound=g.bound,h2=1-g.bc))))
        for j,rule in enumerate(rules()):
            z=run(model,m,b,rule)
            rec=dict(rule=rule,raw=arrays(g.stats(z)),words=tops(z))
            for dose in [.03,.15]:
                scaled,a=scale(clean,z,dose)
                rec[str(dose)]=arrays(dict(**g.stats(scaled),alpha=a))
            save(rec)
            print(j,*rule,'seconds',round(time.monotonic()-start,1),flush=True)
        save(dict(complete=True))

if __name__=='__main__':main(sys.argv[1],Path(sys.argv[2]))
