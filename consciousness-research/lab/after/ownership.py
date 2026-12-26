"""Apply the same teaching examples with an exchange of error magnitudes only."""
from pathlib import Path
import torch,sys,json,time
from learn import tokenizer,create,logits,norm,divergence
from bind import plastic,tune,change
from stimuli import bank_rows,passages
from lessons import material,draw
from sign_run import pack,logit

modes=['ordinary','exchange','order','constant','pairmean']

def residual(z,mode):
    # Data order asserted by material(): category, role, report order.
    e=torch.sigmoid(-z.detach()).view(-1,2,2)
    if mode=='ordinary':return e.flatten()
    if mode=='exchange':return e.flip(1).flatten()
    if mode=='order':return e.flip(2).flatten()
    if mode=='pairmean':return ((e+e.flip(1))*.5).flatten()
    if mode=='constant':return torch.full_like(z,.5)
    raise ValueError(mode)

def update(pair,t,rows,mode):
    net=pair[0]
    params=plastic(net)
    assert all(not p.requires_grad and p.grad is None for p in params)
    for p in params:p.requires_grad_(True)
    try:
        ids=torch.tensor([r['ids'][::1-2*(r['role']^r['world'])] for r in rows],device=net.device)
        b=pack(t,rows,net.device)
        values=logit(pair,b).gather(1,ids)
        z=values[:,0]-values[:,1]
        mult=residual(z,mode)
        assert not mult.requires_grad
        # Backward vector supplied explicitly. No gradient through the permutation.
        grad=torch.autograd.grad(z,params,grad_outputs=-mult/len(rows))
    finally:
        for p in params:p.requires_grad_(False)
    return grad,z.detach().tolist(),mult.tolist()

@torch.no_grad()
def evaluate(pair,t,rows):
    ids=torch.tensor([r['ids'] for r in rows],device=pair[0].device)
    x=logit(pair,pack(t,rows,ids.device))
    v=x.gather(1,ids)
    p=(v-x.logsumexp(-1,keepdim=True)).exp().tolist()
    return [dict(raw=a,winner=w) for a,w in zip(p,x.argmax(-1).tolist(),strict=True)]

def run(m,out,device='cuda'):
    start=time.monotonic()
    t=tokenizer(m)
    pair=create(m,device)
    weights=plastic(pair[0])
    orig=[w.detach().clone() for w in weights]
    neutral=[r for r in bank_rows(t) if r['kind']!='evidence']
    checks=evaluate(pair,t,neutral)
    idx,_,valid,extra=passages(t,17,extra=True)
    cal,mon=[torch.tensor(b,device=device) for b in (valid,extra)]
    with torch.no_grad():
        ref=logits(pair,cal).log_softmax(-1)
        audit=logits(pair,mon).log_softmax(-1)
    data=dict(m=m,torch=str(torch.__version__),neutral=neutral,clean=checks,lines=idx[8:],lessons=[])
    path=Path(out)/(m+'.lessons.json')
    def save():
        path.write_text(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    for n,lesson in enumerate(draw()):
        train,test=material(t,lesson)
        base=evaluate(pair,t,test)
        batch=dict(lesson=lesson,train=train,test=test,base=base,worlds=[])
        for w in [0,1]:
            world={}
            for mode in modes:
                grad,z,e=update(pair,t,train[w],mode)
                if mode=='ordinary':world['margins']=z
                else:assert z==world['margins']
                path_dose=tune(pair,orig,grad,cal,ref)
                scores=evaluate(pair,t,test)
                accuracy=evaluate(pair,t,neutral)
                d=world[mode]=dict(errors=e,grad_norm=norm(grad),search=path_dose,scores=scores,
                      check=accuracy,kl=divergence(pair,cal,ref),audit=divergence(pair,mon,audit),
                      step=norm(x-y for x,y in zip(weights,orig,strict=True)))
                assert abs(d['kl']-.01)<=.0001
                change(pair,orig,grad,0.)
                del grad
            assert evaluate(pair,t,test)==base and evaluate(pair,t,neutral)==checks
            batch['worlds'].append(world)
        data['lessons'].append(batch)
        save()
        print(m,'lesson',n+1,'seconds',round(time.monotonic()-start,1),flush=True)
    data['complete']=True
    save()

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
