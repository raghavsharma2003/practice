"""Exploration on Robin only. Remove long history or reverse its angular contribution.
One recording. No second order, label, readout, or human-selected direction in the edit.
"""
import copy,sys
import torch,numpy as np
from torch.nn.functional import normalize
from isolate import local_lookup,read
from loop import cloneit
from pilot import network,batch,tokenizer
from worlds import instructions,episode
from scipy.special import softmax

def reflect(x,local,kind):
    u=normalize(local,dim=-1)
    if kind=='reflect':
        # Orthogonal map. Preserve the norm and the scalar product with the local key.
        return 2*(x*u).sum(-1,keepdim=True)*u-x
    if kind=='null':return x.norm(dim=-1,keepdim=True)*u
    if kind=='extrapolate':return 1.5*local-.5*x
    raise ValueError(kind)

@torch.inference_mode()
def run(m):
    t=tokenizer(m)
    data=[episode(t,m,('Robin','red','cat','blue','dog',i),instructions[m]) for i in [0,1]]
    prompts=[p[0] for p,_,_ in data]
    _,b=batch(m,prompts)
    _,f=batch(m,[p[0]+q for p,qs,_ in data for q in qs])
    ids=np.stack([r for _,_,r in data])
    k=b['input_ids'].shape[1]
    assert b['attention_mask'].all() and torch.equal(b['input_ids'].repeat_interleave(10,0),f['input_ids'][:,:k])
    net,head=network(m,True)
    # No between-prompt operations in the intervention. local_lookup de-duplicates identical token windows.
    cache=net(**b,use_cache=True).cache
    lookup=local_lookup(net,b['input_ids'],cache)
    def assess(label,tmp):
        z=read((net,head),f,cloneit(tmp,torch.arange(2).repeat_interleave(10)),k).reshape(2,10,-1)
        v=z[np.arange(2)[:,None,None],np.arange(10)[None,:,None],ids]
        e=softmax(v,-1)[:,:,1]
        mass=softmax(z,-1)[np.arange(2)[:,None,None],np.arange(10)[None,:,None],ids].sum(-1)
        print(label,'W',float(e[:,:6].mean()),'flips',int((e[:,:6]>.5).sum()),
              'per group',e[:,:6].reshape(2,2,3).mean(0).astype(float).round(3).tolist(),
              'order correct',int((e[:,6:]<.5).sum()),'coverage',float(mass.mean()),flush=True)
    assess('clean',cache)
    for field in ['keys','values']:
        for kind in ['null','extrapolate','reflect']:
            tmp=copy.deepcopy(cache)
            for (i,name),loc in lookup.items():
                if name!=field:continue
                x=getattr(tmp.layers[i],field)
                z=reflect(x,loc,kind)
                if kind=='reflect':
                    torch.testing.assert_close(z.norm(dim=-1),x.norm(dim=-1),atol=2e-5,rtol=2e-5)
                    torch.testing.assert_close(reflect(z,loc,kind),x,atol=1e-4,rtol=2e-5)
                z[:,:,:6]=x[:,:,:6]
                setattr(tmp.layers[i],field,z)
            assess((field,kind),tmp)

if __name__=='__main__':run(sys.argv[1])
