"""Output only final-layer retained values and the required columns of training logits."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
from model import tokenizer,load
from far import prepare,CLASSES
from exact import Ledger
from forecast_run import study,NEW
from broad import prepare as training_inputs

def roster(m,t,rows):
    if m in 'HR':return json.loads(Path(m+'.unsaid.json').read_text())
    # Dummy CPU labels. This fixture checks transport and scoring only.
    return [dict(group=group,row=i,panel=0,seeds=[112001,112002],
                 target=[t.encode(r['text']+w)[-1] for w in [' was',' never']],
                 banks=['full'],votes=['other']*2) for i,r in enumerate(rows) for group in CLASSES]

def bits(cache):
    full=cache.layers[-1].values
    assert full.ndim==4 and full.dtype==torch.bfloat16
    return full[:,:,-1,:].contiguous().flatten(1).view(torch.uint16).cpu().numpy()

def training(m):
    if m in 'gq':
        t,rows,_,s=prepare(m,'sign')
        arms=[dict(s['arms'][0],control=c,seed=j) for c in CLASSES.values() for j in NEW[:2]]
        return t,rows,arms,s['width']
    s=study(m)
    t,rows,_=training_inputs(m,s)
    arms=s['arms'][2:]
    assert [(a['control'],a['seed']) for a in arms]==[(c,j) for c in CLASSES.values() for j in NEW]
    return t,rows,arms,s['width']

def network(m):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    return load(m,1,'cpu' if m in 'gq' else 'cuda')

@torch.inference_mode()
def train(m,folder,reverse):
    t,rows,arms,width=training(m)
    _,held,_,_=prepare(m,'sign')
    cases=roster(m,t,held)
    if m in 'HR':
        assert len(rows)==96 and not {r['question'] for r in rows}&{r['question'] for r in held}
    cols=sorted({k for p in cases for k in p['target']})
    model=network(m)
    dev=model[1].device
    start=time.monotonic()
    def sample(chunk,arm):
        rs=chunk[::-1] if reverse else chunk
        b=Ledger(model,m,rs,t,dev,arm,width)
        # Without a role swap, reversing rows also reverses both members of each pair.
        z,_=b.evaluate(b.batch(b.buffer,0))
        values=bits(b.ref[False])
        out=z[:,cols].cpu().numpy()
        return (values[::-1],out[::-1]) if reverse else (values,out)
    order=list(enumerate([None]+arms))
    x=y=None
    for i,a in (order[::-1] if reverse else order):
        v,z=map(np.concatenate,zip(*(sample(rows[j:j+64],a) for j in range(0,len(rows),64)),strict=True))
        if x is None:
            x=np.empty((len(order),*v.shape),dtype=v.dtype)
            y=np.empty((len(order),*z.shape),dtype=z.dtype)
        x[i]=v
        y[i]=z
        if i%8==0:print('training',i,round(time.monotonic()-start,1),flush=True)
    np.savez_compressed(folder/f'{m}.learn.npz',values=x,logits=y,columns=cols)

if __name__=='__main__':
    train(sys.argv[1],Path(sys.argv[2]),len(sys.argv)>3)
