"""Clean stepwise log probabilities on the original token paths with no re-sampling."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from model import load,tokenizer
from triad import Three,SEEDS,blocks,panel,protocol

def incoming(m,dev=None):
    return (dev if dev else Path('incremental_inputs'))/(m+'.npz')

def extract(m,dev=None):
    from trial_gap import stream
    t=tokenizer(m,1)
    n=len(panel(m,t))//3
    seeds=SEEDS[:1] if dev else SEEDS
    k=protocol(m,seeds[0])['score']
    shape=(len(seeds),2,2,n,3,k)
    ids=np.full(shape,-1,dtype=np.int32)
    full=np.full((*shape[:-1],3,k),np.nan)
    diagonal=np.full((len(seeds),2,n,3,k),np.nan)
    for j,seed in enumerate(seeds):
        for offset,arm,r,paths,lp,trace in stream(m,seed,dev):
            assert offset%3==0
            sl=slice(offset//3,offset//3+len(lp))
            assert (ids[j,arm,r,sl]==-1).all()
            ids[j,arm,r,sl]=paths.reshape(len(lp),3,k)
            full[j,arm,r,sl]=lp
            if arm==0:diagonal[j,r,sl]=trace.reshape(len(lp),3,k)
    assert ids.min()>=0 and ids.max()<len(t) and np.isfinite(full).all() and np.isfinite(diagonal).all()
    return ids,full,diagonal

@torch.inference_mode()
def run(m,dest,dev=None):
    device='cpu' if dev else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t=tokenizer(m,1)
    rows=panel(m,t)
    model=load(m,1,device)
    packed=np.load(incoming(m,dev))['ids']
    s=protocol(m,SEEDS[0])
    assert packed.shape==((1 if dev else 3),2,2,len(rows)//3,3,s['score'])
    tic=time.monotonic()
    with (dest/(m+'.incremental.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,rows=rows,shape=list(packed.shape)))
        for sl in blocks(rows):
            prompt=Three(model,m,rows[sl],t,device,None,s['width'])
            first,_=prompt.start()
            # Original prefill, projection size, append path, precision and cache cloning.
            calls=0
            for j,a,r,i in np.ndindex((*packed.shape[:3],3)):
                source=packed[j,a,r,sl.start//3:sl.stop//3,i]
                path=torch.tensor(source,dtype=torch.long,device=device).repeat_interleave(3,0)
                z,mask,cache=first,prompt.prefix,prompt.branch(False)
                calls+=1
                terms=[]
                for k in range(path.shape[-1]):
                    if k:
                        mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
                        z,_=prompt.append(cache,path[:,k-1:k].contiguous(),mask)
                    lp=z.double().log_softmax(1)
                    terms.append(lp.gather(1,path[:,k:k+1]))
                out=torch.cat(terms,1).view(len(source),3,-1)
                emit(dict(pos=[sl.start,j,a,r,i],ids=source.tolist(),lp=out.tolist()))
                del cache
            prompt.audit(calls)
            print('through',sl.stop,'of',len(rows),'seconds',round(time.monotonic()-tic,2),flush=True)
            del prompt
        emit(dict(complete=True))

if __name__=='__main__':
    m,action=sys.argv[1:3]
    dev=Path(sys.argv[3]) if m in 'gq' else None
    if action=='export':
        ids=extract(m,dev)[0]
        p=incoming(m,dev)
        p.parent.mkdir(exist_ok=True)
        np.savez_compressed(p,ids=ids)
        print(m,p,ids.shape)
    else:
        assert action=='score'
        run(m,Path(sys.argv[3]),dev)
