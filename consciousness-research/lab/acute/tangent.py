"""Local sensitivity of a decision to shared per-unit random signs or fixed-size subsets."""
from pathlib import Path
from contextlib import contextmanager
import time,json,sys
import numpy as np
import torch
from point import prepare
from model import tokenizer,load,run
from timing import proposed,stable,mask_change

OLD=tuple(range(40201,40265))
NEW=tuple(range(77301,77333))
GROUPS=('sign','fixed_scale','sparse')
REGIONS=('cue','near','body')

def random_units(n,j,device,seeds):
    signs=[]
    subsets=[]
    for s in seeds:
        gen=torch.Generator(device=device).manual_seed(s*10000+j)
        mask=torch.zeros(n,device=device)
        mask[torch.randperm(n,generator=gen,device=device)[:n//8]]=1
        subsets.append(mask)
        gen.manual_seed(1200000000+s*10000+j)
        signs.append(torch.randint(2,(n,),device=device,generator=gen)*2.-1)
    return torch.stack(signs).T.contiguous(),torch.stack(subsets).T.contiguous()

def predict(g,d,sign,subset):
    # No dependence on a sampled response. Keep the exact normalization by layer AND position.
    v=g*d
    v0=v@sign
    v1=v@subset
    d2=d.square()
    norm=d2.sum(-1,keepdim=True).sqrt()
    sub=(d2@subset).sqrt()
    return torch.stack((v0,v1*(d.shape[-1]/(d.shape[-1]//8))**.5,v1*norm/sub.clamp_min(1e-12)),0)

def real_check(pred,g,d,j,seeds,check_all=False):
    for i in (range(len(seeds)) if check_all else [0,len(seeds)-1]):
        for slot,key in [(0,'sign_1'),(2,'lag_8')]:
            z=mask_change(d,seeds[i],j,0,key)
            actual=(g*z).sum(2)
            torch.testing.assert_close(actual,pred[slot,:,:,i],atol=2.e-5,rtol=3.e-4)

@contextmanager
def capture(net,kind,indices):
    handles=[]
    table={}
    def store(j):
        mlp=net.layers[j].mlp
        record=table[j]={}
        def gate(mod,args,y):
            record['g']=mlp.act_fn(y.detach())
        def up(mod,args,y):
            record['u']=y.detach()
        def down(mod,args):
            x=args[0]
            # Only the first target in the frozen model needs to create a graph.
            if not x.requires_grad:x=x.detach().requires_grad_(True)
            g,u=record.pop('g'),record.pop('u')
            assert torch.equal(g*u,x.detach())
            d=proposed(g.float(),u.float(),kind)
            record['d']=stable(d,x.detach().float().norm(dim=-1,keepdim=True))[0]
            record['act']=x
            return (x,)
        handles.append(mlp.gate_proj.register_forward_hook(gate))
        handles.append(mlp.up_proj.register_forward_hook(up))
        handles.append(mlp.down_proj.register_forward_pre_hook(down))
    try:
        for j in indices:store(j)
        yield table
    finally:
        for h in handles:h.remove()

def derivative(model,m,inputs,rows,indices,kind):
    with torch.enable_grad(),capture(model[0],kind,indices) as tab:
        z=run(model,m,inputs,micro=len(rows))
        ix=torch.arange(len(rows),device=z.device)
        gap=z[ix,[r['base'] for r in rows]]-z[ix,[r['clean'] for r in rows]]
        grads=torch.autograd.grad(gap.sum(),[v['act'] for v in tab.values()])
    return gap.detach(),[(j,u.float(),v['d']) for (j,v),u in zip(tab.items(),grads,strict=True)]

def zones(rows,b):
    dev=b['input_ids'].device
    p=torch.arange(b['input_ids'].shape[1],device=dev)
    mask=lambda k:torch.tensor([r[k] for r in rows],device=dev)[:,None]
    all_slots=p<mask('n')-4
    cue=p==mask('role_pos')
    regions=torch.stack((cue,all_slots&~cue&(p<6),all_slots&(p>=6)),0)
    assert torch.equal(all_slots.long(),regions.sum(0))
    return regions.float()

def assessment(m,path,pending=NEW,check_all=False):
    large=m in 'RH'
    dev='cuda' if large else 'cpu'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    spec=json.loads(Path('SEED_PANEL.json').read_text())[dict(g='H',q='R').get(m,m)]
    if not large:spec['decisions']=spec['decisions'][:1]
    entries,b=prepare(m,tokenizer(m,1),spec,dev)
    kind=spec['conditions'][0]['kind']
    model=load(m,1,dev)
    depth=len(model[0].layers)
    indices=list(range(depth//3)) if kind=='branch' else list(range(depth//3,2*depth//3))
    seeds=OLD+pending if large else OLD[:2]+pending[:2]
    n=model[0].layers[indices[0]].mlp.down_proj.in_features
    matrices={j:random_units(n,j,dev,seeds) for j in indices}
    coeff=torch.zeros((len(indices),3,n),device=dev,dtype=torch.float64)
    est=[]
    logits=[]
    start=time.monotonic()
    for i in range(0,len(entries),4):
        rows=entries[i:i+4]
        inp={k:x[i:i+4] for k,x in b.items()}
        area=zones(rows,inp)
        gap,details=derivative(model,m,inp,rows,indices,kind)
        assert torch.isfinite(gap).all()
        logits.extend(gap.cpu().tolist())
        total=torch.zeros((3,3,len(rows),len(seeds)),dtype=torch.float64,device=dev)
        for k,(j,g,d) in enumerate(details):
            assert torch.isfinite(g).all() and torch.isfinite(d).all()
            pred=predict(g,d,*matrices[j])
            if i==0:real_check(pred,g,d,j,seeds,check_all)
            total+=torch.einsum('gnts,ant->gans',pred,area).double()
            beta=torch.einsum('ant,ntu->anu',area,d*g).double()
            coeff[k]+=(beta[:,::2]-beta[:,1::2]).sum(1)/(len(entries)//2)
        del details,g,d,beta,pred
        est.append(total.cpu().numpy())
        print('sensitivity',i,round(time.monotonic()-start,2),flush=True)
    data=dict(layers=indices,seeds=seeds,coeff=coeff.cpu().numpy(),gap=logits,projections=np.concatenate(est,axis=2),
              decisions=json.dumps(spec['decisions']),groups=GROUPS,regions=REGIONS)
    y=data['projections']
    mean=(y[:,:,::2]-y[:,:,1::2]).mean(2)
    for col,scale in [(0,1.),(1,(n/(n//8))**.5)]:
        target=sum(coeff[k]@matrices[j][col].double()*scale for k,j in enumerate(indices))
        np.testing.assert_allclose(target.cpu().numpy(),mean[col],atol=5e-5,rtol=1e-4)
    assert all(np.isfinite(data[v]).all() for v in ['coeff','gap','projections'])
    with (path/(m+'.tangent.npz')).open('xb') as out:np.savez_compressed(out,**data)
    print('PASS agreement and finite values',n,len(entries),len(seeds))

if __name__=='__main__':
    assessment(sys.argv[1],Path(sys.argv[2]))
