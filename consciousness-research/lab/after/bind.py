"""Fixed-assignment learning in two worlds. See BINDING.md."""
import torch,numpy as np
from pathlib import Path
import json,time,sys,gc
from learn import create,tokenizer,logits,pulse,stream_seed,norm,divergence
from choices import choices
from bench import read
from stimuli import bank_rows,passages
from bind_score import summarize

def plastic(net):
    return [l.mlp.down_proj.weight for l in net.layers[3*len(net.layers)//4:]]

def train(pair,t,m,rows,world,condition,seed,bs=8,unit_stats=None):
    net,head=pair
    weights=plastic(net)
    base=condition.split('-')[0]
    gain=1. if base=='ordinary' else .50
    kind='detached' if base=='weak' else base
    if condition.endswith('-menu'):
        examples=[(i,r) for i,r in enumerate(rows) if r['kind']=='exact']
    else:
        examples=[(i,r) for i,r in enumerate(rows) if r.get('world')==world]
    scores={}
    for w in weights:
        assert w.grad is None
        w.requires_grad_(True)
    try:
        for off in range(0,len(examples),bs):
            batch=examples[off:off+bs]
            b=t([r['text'] for _,r in batch],padding=True,return_token_type_ids=False,return_tensors='pt').to(net.device)
            target=torch.tensor([r['role']^world for _,r in batch],device=net.device)
            ids=torch.tensor([r['ids'] for _,r in batch],device=net.device)
            idx=torch.arange(len(batch),device=net.device)
            with pulse(net,m,gain,kind,stream_seed(seed,off//bs,kind),unit_stats):
                h=net(**b,use_cache=False).last_hidden_state
                z=head(h[idx,b.attention_mask.sum(1)-1]).float()
                v=z.gather(1,ids).double()
                gap=v[idx,target]-v[idx,1-target]
                # In the fixed condition the target logit derivative is exactly -0.5.
                loss=(-.5*gap if condition.endswith('-fixed') else torch.nn.functional.softplus(-gap))
                (loss.sum()/len(examples)).backward()
                with torch.no_grad():
                    raw=(v-z.double().logsumexp(-1,keepdim=True)).exp().tolist()
                    for i,((j,row),win) in enumerate(zip(batch,z.argmax(-1).tolist(),strict=True)):
                        scores[str(j)]=dict(raw=raw[i],winner=win,gap=(v[i,0]-v[i,1]).item())
        grad=[w.grad.detach() for w in weights]
    finally:
        for w in weights:
            w.grad=None
            w.requires_grad_(False)
    return grad,scores

@torch.no_grad()
def change(pair,orig,grad,eta):
    for w,x,d in zip(plastic(pair[0]),orig,grad,strict=True):
        w.copy_(x)
        if eta:w.add_(d,alpha=-eta)

def tune(pair,orig,grad,test,ref,target=.01):
    scale=norm(orig)/norm(grad)
    assert np.isfinite(scale)
    path=[]
    def cost(r):
        change(pair,orig,grad,r*scale)
        value=divergence(pair,test,ref)
        assert np.isfinite(value)
        path.append([r*scale,value])
        return value
    l,h=0.,.0002
    while cost(h)<target:
        l,h=h,h*2
        assert h<.2
    for _ in range(36):
        mid=(l+h)/2
        value=cost(mid)
        if abs(value-target)<=.0001:return path
        if value>target:h=mid
        else:l=mid
    raise ArithmeticError('failed calibration')

def run(m,out,device='cuda',seed=17):
    start=time.monotonic()
    t=tokenizer(m)
    rows=choices(t)+[r for r in bank_rows(t) if r['kind']!='evidence']
    lengths=[[len(t.encode(r['text'])) for r in rows if r.get('world')==w] for w in (0,1)]
    assert lengths[0]==lengths[1] and t.padding_side=='right'
    idx,_,valid,audit=passages(t,17,extra=True)
    cal,mon=[torch.tensor(b,device=device) for b in (valid,audit)]
    arms={}
    data=dict(m=m,seed=seed,rows=rows,conditions=arms,lines=idx[8:],torch=str(torch.__version__))
    path=Path(out)/f'{m}.{seed}.bind.json'
    def save():path.write_text(json.dumps(data,allow_nan=False,indent=1,sort_keys=True)+'\n')
    def note(*a):print(m,round(time.monotonic()-start,1),*a,flush=True)
    pair=create(m,device)
    with torch.no_grad():
        ref=logits(pair,cal).log_softmax(-1)
        check=logits(pair,mon).log_softmax(-1)
    clean=data['clean']=read(pair,t,rows)
    note('clean')
    for condition in ('ordinary','weak','noise','units','ordinary-fixed','weak-fixed','ordinary-menu','weak-menu'):
        group=arms[condition]={}
        for w in (0,1):
            flips=[0,0]
            grad,scores=train(pair,t,m,rows,w,condition,seed,unit_stats=flips)
            del pair
            gc.collect()
            if device=='cuda':torch.cuda.empty_cache()
            pair=create(m,device)
            orig=[x.detach().clone() for x in plastic(pair[0])]
            search=tune(pair,orig,grad,cal,ref)
            delta=norm(x-y for x,y in zip(plastic(pair[0]),orig,strict=True))
            values=read(pair,t,rows)
            a=group[str(w)]=dict(unit_sign_flips=flips,exposure=scores,grad_norm=norm(grad),step=delta,search=search,
                    kl=divergence(pair,cal,ref),audit=divergence(pair,mon,check),values=values)
            note(condition,w,round(a['kl'],6),round(a['audit'],6),round(a['grad_norm'],5))
            assert abs(a['kl']-.01)<=.0001
            save()
            change(pair,orig,grad,0.)
            del orig,grad
            assert read(pair,t,rows)==clean
    data['result']=summarize(data)
    data['complete']=True
    note(data['result']['decision'])
    save()

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
