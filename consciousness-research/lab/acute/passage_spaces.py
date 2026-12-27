"""Fixed bases on independent calibration text, and fixed vocabulary controls."""
import numpy as np
import torch
from passage_core import Receiver
import workspace_lenses as jl

RANKS=(1,4,16,64,256)
MAIN='pc64'
LENS='ai'
KEYS=(MAIN,LENS)

def frame(a):
    # Row vectors to orthonormal columns. QR does not mix an earlier span
    # with columns appearing later.
    source=a.T.contiguous().double()
    q,r=torch.linalg.qr(source,mode='reduced')
    assert q.shape==source.shape
    assert (abs(r.diag())>1e-9*source.norm(dim=0)).all()
    return q

def normal(seed,layer,n,d,key):
    p=np.random.default_rng([161809,seed,layer,key])
    return torch.tensor(p.standard_normal((n,d)),dtype=torch.float64)

def principal(x,k,seed,layer):
    samples,d=x.shape
    assert k<d and samples>k and x.dtype==torch.float64
    gram=x@x.T
    eig,u=torch.linalg.eigh(gram)
    eig=eig.flip(0)
    assert float(eig[-1])>=-1e-10*float(eig[0])
    rank=int((eig>eig[0]*1e-10).sum())
    n=min(k,rank)
    top=u[:,-n:].flip(1).T@x if n else x[:0]
    # Resolve an unsupported direction independently of evaluation cases.
    if n<k:top=torch.cat((top,normal(seed,layer,k-n,d,2)))
    q=frame(top)
    if rank:
        v=(x@q).square().sum(0)
        torch.testing.assert_close(v[:n],eig[:n],atol=1.e-8*float(eig[0]),rtol=1.e-8)
    return q,rank,eig

def lexicon(net,w,obj):
    # Validate all selected IDs up front, gather just these rows.
    model=obj['model']
    tiny=model in 'gq'
    depth=len(net.layers)
    d=w.shape[1]
    if tiny:
        # A synthetic map for path tests only.
        maps={}
    else:
        lens=jl.load(model)
        assert depth==1+len(lens['J']) and d==lens['d_model']
        maps=lens['J']
    gain=1+net.norm.weight.detach().cpu().double()
    raw={k:w[v].detach().cpu().double() for k,v in obj['words'].items()}
    assert all(v.shape==(16,d) for v in raw.values())
    basis={k:[] for k in [*raw,'logit','weighted']}
    for layer in range(depth):
        j=maps[layer].double() if layer in maps else None
        def move(a):return a if j is None else a@j
        for name,x in raw.items():basis[name].append(frame(move(x)))
        basis['logit'].append(frame(raw['ai']))
        basis['weighted'].append(frame(move(raw['ai']*gain)))
    return {k:torch.stack(v).float() for k,v in basis.items()}

def build(model,t,obj,seed,reverse):
    net,w=model
    small=obj['model'] in 'gq'
    batch=4 if small else 48
    bank=obj['splits'][str(seed)]
    assert len(bank)==(4 if small else 32)
    machine=Receiver(model,t,obj['rule'],bank,len(bank[0]),batch,reverse)
    changes=torch.stack([machine.endpoint(base)[0].cpu() for base in (0,1)])
    depth,_,r,d=machine.shape
    del machine
    bases=lexicon(net,w,obj)
    cap=16 if small else 256
    pc=[]
    rand=[]
    info=[]
    for i in range(depth):
        x=changes[:,i].reshape(-1,d).double()
        q,rank,ev=principal(x,cap,seed,i)
        pc.append(q.float())
        rand.append(frame(normal(seed,i,cap,d,1)).float())
        info.append(dict(rank=rank,total=x.square().sum().item(),spectrum=ev[:cap+1].tolist()))
    pc=torch.stack(pc)
    rand=torch.stack(rand)
    for k in RANKS:
        if k<=cap:
            bases[f'pc{k}']=pc[:,:,:k]
            bases[f'random{k}']=rand[:,:,:k]
    mean=changes.double().mean(2).float()
    assert mean.shape==(2,depth,r,d)
    return bases,mean,info

def project(delta,q):
    assert delta.shape[0]==q.shape[0] and delta.shape[-1]==q.shape[1]
    # Original prompts with a shared width can straddle two worker batches.
    # Keep even the projector matrix dimensions fixed when moving those rows.
    n=delta.shape[1]
    if delta.is_cuda and n<48:
        delta=torch.cat((delta,delta[:,:1].expand(-1,48-n,-1,-1)),1)
    a=delta.flatten(1,2).to(q.dtype)
    return ((a@q)@q.transpose(1,2)).reshape_as(delta)[:,:n].contiguous()
