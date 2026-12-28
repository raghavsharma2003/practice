"""12-token continuations off fresh state copies, including the formatting token."""
from copy import deepcopy
from pathlib import Path
import sys,time
import numpy as np
import torch
from far import prepare
from quote_inputs import batches,roster,KINDS
from unsaid_train import network
from unsaid_core import Interrupted,compare
from reason_inputs import digest

def complete(c,suffix,length):
    cache=deepcopy(c.cache)
    c.status.append(torch.stack(list(compare(c.cache,cache))).any())
    x=torch.tensor(suffix,device=c.w.device)
    assert torch.equal(x[::2],x[1::2])
    mask=c.mask
    out=[]
    for _ in range(length):
        mask=torch.cat([mask,torch.ones_like(x)],1)
        pos=(mask.cumsum(1)-1)[:,-x.shape[1]:]
        y=c.net(input_ids=x,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True)
        assert y.cache is cache
        z=y.last_hidden_state[:,-1].contiguous().float()@c.w.T
        c.status.append(~torch.isfinite(z).all())
        k=z.argmax(1)
        out.append(k)
        x=k[:,None].contiguous()
    return torch.stack(out,dim=-1)

@torch.inference_mode()
def study(m,group,folder,rev):
    t,rows,_,spec=prepare(m,group)
    trial=roster(m)
    model=network(m)
    length=12 if m in 'HR' else 5
    result={}
    start=time.monotonic()
    for k,(width,batch) in enumerate(batches(m,t,rows,trial,group,rev)):
        idx,cases,inputs,queries=zip(*batch)
        order=slice(None,None,-1 if rev else 1)
        seeds=[s for p in cases for s in p['seeds'][order]]
        c=Interrupted(model,[x for seq in inputs for x in (seq,seq)],t,width,spec['arms'][0],seeds)
        views=[]
        for cut in (False,True):
            c.prefill(cut)
            win=c.z.argmax(1).tolist()
            if m in 'HR':assert win==[v for p in cases for v in p['target'][order]]
            answers=[None]*len(KINDS)
            for j in list(range(len(KINDS)))[order]:
                suffix=[q[j] for q in queries for _ in range(2)]
                answers[j]=complete(c,suffix,length)
            block=torch.stack(answers,dim=1).reshape(len(batch),2,len(KINDS),length)
            views.append(block.cpu().numpy()[:,order])
            c.verify()
        ids=np.stack(views,axis=1)
        for j,i in enumerate(idx):
            key=digest([inputs[j],queries[j]])
            if i in result:
                assert key==result[i][0] and np.array_equal(ids[j],result[i][1])
            else:result[i]=(key,ids[j].copy())
        print(group,k+1,len(result),round(time.monotonic()-start,1),flush=True)
        del c
    ix=sorted(result)
    assert ix==[i for i,x in enumerate(trial) if x['group']==group]
    hashes,data=zip(*(result[i] for i in ix))
    np.savez_compressed(folder/f'{m}.{group}.quote.npz',idx=ix,hashes=hashes,kinds=KINDS,ids=np.stack(data))

if __name__=='__main__':
    m,g,p,*flags=sys.argv[1:]
    assert flags in ([],['reverse'])
    study(m,g,Path(p),bool(flags))
