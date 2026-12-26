"""Separate role-pair mean and difference at complete residual-stream cuts."""
import json,time,sys
from pathlib import Path
import torch
from model import load,tokenizer
from timing import hook
from point import prepare

def plan(m):
    choices=json.loads(Path('POINT.json').read_text())[m]
    arms=json.loads(Path('BROAD.json').read_text())[m]['arms']
    return dict(decisions=choices['decisions'],arms=arms)

def split(x):
    a,b=x.float().chunk(2,1)
    center=(a+b)*.5
    diff=(a-b)*.5
    return center,diff

def between(source,target,component,mask):
    assert source.shape==target.shape and source.shape[0]%2==0
    def pair(x):return x.reshape(-1,2,*x.shape[1:])
    a,b=split(pair(source))
    u,v=split(pair(target))
    mu,delta={'both':(u,v),'shared':(u,b),'role':(a,v),'negate':(a,-b),'erase':(a,0*b)}[component]
    y=torch.cat([mu+delta,mu-delta],1).reshape_as(source).to(source.dtype)
    if component=='both':
        # Direct donor replacement is definitive, even at extreme exponent differences.
        y=target
    return torch.where(mask[:,:,None],y,source)

def bands(net,arm):
    n=len(net.layers)
    start={'early':n//3,'middle':2*n//3}[arm['rule'][1]]
    return {k:net.layers[k] if k<n else net.norm for k in (start,(n+start)//2,n)}

def block(model,rows,batch,arms,emit):
    net,w=model
    attn=batch['attention_mask']
    ix=torch.arange(len(rows),device=attn.device)
    last=attn.sum(1)-1
    step=torch.arange(attn.shape[1],device=attn.device)[None,:]
    n,role,c,b=[torch.tensor([x[k] for x in rows],device=attn.device)
                for k in ('n','role_pos','clean','base')]
    assert all(a['withdraw']==4 and a['window']=='both' and
        a['rule'][1]==arms[0]['rule'][1] for a in arms)
    active=step<(n[:,None]-4)
    cuts=bands(net,arms[0])
    sites=dict(all=attn.bool(),cue=step==role[:,None],tail=attn.bool()&~active,
        rest=attn.bool()&active&(step!=role[:,None]))
    assert torch.equal(sum(sites[k].int() for k in ('cue','tail','rest')),attn.int())
    for region in sites.values():assert torch.equal(region[::2],region[1::2])
    def run(arm=None,save=None,replacement=None):
        handles=[]
        if save is not None:
            for k,module in cuts.items():
                def capture(mod,args,j=k):save[j]=args[0].clone()
                handles.append(module.register_forward_pre_hook(capture))
        if replacement is not None:
            k,x=replacement
            def put(mod,args):
                assert x.shape==args[0].shape
                return (x,*args[1:])
            handles.append(cuts[k].register_forward_pre_hook(put))
        conf=dict(rule=None) if arm is None else dict(rule=arm['rule'],control=arm['control'],
                  seed=arm['seed'],active=active)
        try:
            with hook(net,**conf):
                h=net(**batch,use_cache=False).last_hidden_state[ix,last].float()
            return h@w.T
        finally:
            for h in handles:h.remove()
    ref={}
    clean=run(save=ref)
    tmp=clean.clone()
    tmp[ix,c]=tmp[ix,b]=-torch.inf
    competitor=tmp[::2].argmax(1).repeat_interleave(2)
    del tmp
    def score(z):
        other=z.clone()
        other[ix,c]=-torch.inf
        lp=clean.double().log_softmax(1)
        kl=(lp.exp()*(lp-z.double().log_softmax(1))).sum(1)
        return {k:x.tolist() for k,x in dict(kl=kl,gap=z[ix,b]-z[ix,c],
                decoy=z[ix,b]-z[ix,competitor],winner=z.argmax(1),
                log_rest=z[ix,b]-other.logsumexp(1)).items()}
    emit(dict(clean=score(clean),competitor=competitor.tolist(),cuts=list(cuts)))
    for k in cuts:
        flipped=run(replacement=(k,between(ref[k],ref[k],'negate',sites['all'])))
        # Swapping every position including the cue must swap the actual decision.
        error=(flipped-clean[ix^1]).abs().amax(1)
        erased=run(replacement=(k,between(ref[k],ref[k],'erase',sites['all'])))
        eq=(erased-erased[ix^1]).abs().amax(1)
        emit(dict(cut=k,swapped=error.tolist(),erased=eq.tolist(),pool=score(erased)))
    for j,arm in enumerate(arms):
        traces={}
        z=run(arm,save=traces)
        emit(dict(arm=arm,raw=score(z)))
        for k in cuts:
            source,target=ref[k],traces[k]
            # Exact full replacement into an otherwise clean run checks completeness.
            other=run(replacement=(k,between(source,target,'both',sites['all'])))
            error=(other-z).abs().amax(1)
            paths={}
            for kind in ['shared','role']:
                paths[kind]=score(run(replacement=(k,between(source,target,kind,sites['all']))))
            if j==0 and k==min(cuts):
                for label in ['cue','tail','rest']:
                    for kind in ['shared','role','both']:
                        for direction,first,second in [('give',source,target),('restore',target,source)]:
                            x=between(first,second,kind,sites[label])
                            paths[label+'_'+kind+'_'+direction]=score(run(replacement=(k,x)))
            emit(dict(cut=k,donor=error.tolist(),paths=paths))

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t=tokenizer(m,1)
    start=time.monotonic()
    rows,data=prepare(m,t,spec,dev)
    model=load(m,1,dev)
    with (dest/(m+'.splice.txt')).open('x') as f:
        def emit(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,model=m,rows=rows))
        for i in range(0,len(rows),32):
            ix=slice(i,i+32)
            emit(dict(offset=i))
            block(model,rows[ix],{k:v[ix] for k,v in data.items()},spec['arms'],emit)
            print('block',i,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=plan(dict(g='H',q='R').get(m,m))
    if m in 'gq':
        torch.set_num_threads(3)
        spec.update(decisions=spec['decisions'][:2],arms=spec['arms'][:1])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
