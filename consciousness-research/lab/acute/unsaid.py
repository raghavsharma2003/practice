"""Report from the original cache and a replay with a clean earlier context."""
from pathlib import Path
from collections import defaultdict
import sys,time
import torch
import numpy as np
from unsaid_train import network,roster
from unsaid_inputs import panels
from unsaid_core import Interrupted,respond,distances
from far import prepare

def batches(m,t,rows,roster,group,rev):
    groups=defaultdict(list)
    small=m in 'gq'
    size=2 if small else 32
    for j,p in enumerate(roster):
        if p['group']!=group:continue
        i=p['row']
        if small and i>=2:continue
        stem=rows[i]['text']
        q=panels(t,stem,sorted(p['target']))
        width=max(r['n'] for r in rows[(i//64)*64:(i//64+1)*64])
        groups[width,tuple(len(v[0]) for v in q)].append((j,t.encode(stem),p,q))
    for (width,_),lst in groups.items():
        if rev:
            a=len(lst)//2
            lst=lst[a::-1]+lst[:a:-1]
        for start in range(0,len(lst),size):
            chunk=lst[start:start+size]
            valid=len(chunk)
            pad=[chunk[i%valid] for i in range(size)]
            if rev:pad=pad[::-1]
            yield width,valid,pad

@torch.inference_mode()
def study(m,group,folder,reverse=False):
    t,rows,_,spec=prepare(m,group)
    trial=roster(m,t,rows)
    model=network(m)
    small=m in 'gq'
    todo=[0,1,8,17,24,25] if small else list(range(26))
    result={}
    targets={}
    begin=time.monotonic()
    for k,(width,n,batch) in enumerate(batches(m,t,rows,trial,group,reverse)):
        idx,inputs,cases,query=zip(*batch,strict=True)
        seeds=[s for p in cases for s in (p['seeds'][::-1] if reverse else p['seeds'])]
        c=Interrupted(model,[x for seq in inputs for x in [seq,seq]],t,width,spec['arms'][0],seeds)
        arms=[]
        for cut in [False,True]:
            c.prefill(cut)
            if not cut:
                expected=[v for p in cases for v in (p['target'][::-1] if reverse else p['target'])]
                best=c.z.argmax(1)
                if not small:assert best.tolist()==expected
                choice=torch.tensor([sorted(p['target']) for p in cases for _ in range(2)],device=best.device)
                largest=c.z.max(1,keepdim=True).values
                count=(c.z==largest).sum(1,keepdim=True)
                top=torch.cat((best[:,None],count,c.z.gather(1,choice)),1).double().reshape(len(batch),8)
                pre=torch.cat([distances(c.z),top],1).cpu().numpy()
            out=[respond(c,[q[j] for q in query],sham=(j==0 if small else j<8 or j>=24)) for j in todo]
            arms.append(torch.stack(out,1).cpu().numpy())
            c.verify()
        ans=np.stack(arms,1)
        assert np.isfinite(ans).all()
        for j,i in enumerate(idx):
            ids=[query[j][r][1:3] for r in todo]
            assert ids==targets.setdefault(i,ids)
            x=c.v[2*j:2*j+2]
            y=ans[j]
            z=pre[j]
            if reverse:
                x=x[::-1]
                y=y[...,np.r_[0:2,7:12,2:7]]
                z=z[np.r_[0:2,6:10,2:6]]
            if i in result:
                assert all(np.array_equal(r,s) for r,s in zip((x,y,z),result[i],strict=True))
            else:result[i]=(x,y,z)
        print(group,k,n,len(result),round(time.monotonic()-begin,1),flush=True)
        del c
    key=sorted(result)
    x,y,z=[np.stack(v) for v in zip(*(result[k] for k in key),strict=True)]
    np.savez_compressed(folder/f'{m}.{group}.unsaid.npz',idx=key,queries=todo,
                        target_ids=[targets[i] for i in key],values=x,answers=y,prefix=z)

if __name__=='__main__':
    study(sys.argv[1],sys.argv[2],Path(sys.argv[3]),len(sys.argv)>4)
