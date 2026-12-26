"""Carry each clean continuation across speaker assignments."""
from pathlib import Path
import sys
import numpy as np
import torch
from physical import teacher,prepare
from envelope import envelope
from rowdose import collect

def plan(m):
    return dict(envelope(dict(g='H',q='R').get(m,m)),ceiling=1.8,refine=11,yoked=True)

def score(w,base,v,ids):
    kl,lp=[],[]
    for x,y,z in zip(base.flatten(0,1).split(48),v.flatten(0,1).split(48),ids.flatten().split(48),strict=True):
        p=(x.float()@w.T).double().log_softmax(1)
        q=(y.float()@w.T).double().log_softmax(1)
        kl.append((p.exp()*(p-q)).sum(1))
        lp.append(q.gather(1,z[:,None]))
    return dict(kl=torch.cat(kl).view(ids.shape).tolist(),lp=torch.cat(lp).view(ids.shape).tolist())

def panel(b,h,paths,reference):
    before=b.n.copy()
    hidden=[teacher(b,h,x[:,:-1].contiguous()) for x in paths]
    if reference is None:reference=hidden
    data=[score(b.model[1],x,y,z) for x,y,z in zip(reference,hidden,paths,strict=True)]
    assert b.n==[before[0]+2,before[1]] and not torch.stack(b.error[0]).any()
    return data,reference

def measure(j,b,h,ids,context,init,spec,d):
    if j==0:
        own=torch.tensor(ids,device=h.device)[:,:spec['steps']].contiguous()
        paths=[own,own[torch.arange(len(own),device=h.device)^1]]
        ref=None
    else:paths,ref=context
    out,ref=panel(b,h,paths,ref)
    assert np.array_equal(d,np.array(out[0]['kl']))
    result=dict(chosen=out)
    if j>1:
        template=spec['arms'][j-1]
        assert template['rule'][-1]==spec['arms'][0]['rule'][-1]
        fixed,_,hf=init(template)
        result['fixed'],_=panel(fixed,hf,paths,ref)
    return result,(paths,ref)

if __name__=='__main__':
    m=sys.argv[1]
    spec=plan(m)
    if len(sys.argv)==2:
        _,_,rows,_=prepare(m,spec)
        print(m,len(rows),len(spec['arms'])+1,spec['arms'][0])
    elif m in 'gq':
        spec.update(indices=spec['indices'][:2],length=4,steps=3,refine=2,arms=spec['arms'][:4])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
