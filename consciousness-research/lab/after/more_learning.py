"""More ways of assigning credit, same paired primary score. Plan in COMPETITION.md."""
from pathlib import Path
import torch,json,sys,time
from record import sample,rows,WORLDS
from learning import setup,DEVS,ids,world_targets,evaluate,match,distance,neutral
from sign_run import pack
from plasticity import capture,factors,sites,write,length
from competitive import geometry,local_update
from suffix import cached

def recipes():
    return ['full','ordinary','fullflat','center','ridge0.1','ridge0.01']+[
        f'{r}:{k}:{e}' for (r,scales,errors) in [
        ('local',[.5,.8,.95,1],['ce','equal']),
        ('global',[.95,1],['ce','equal']),
        ('sharp',[.95,1],['ce','equal']),
        ('pre',[1],['ce','equal']),
        ('project',[.95],['ce','equal']),
        ('decorrelate',[.8,.95,1],['ce','equal']),
        ('tangent',[.1,.01,.001],['ce','equal']),
        ('ridge',[.1,.01,.001],['equal','root']),
        ('mean',[1],['equal']),
        ] for k in scales for e in errors]

def alternative(fs,raw,kind,seed):
    # Replace only the change to presynaptic factors. Same response, error and teaching labels.
    out=[]
    for j,((u,v),(a,d)) in enumerate(zip(fs,raw,strict=True)):
        assert u.shape==a.shape
        rng=torch.Generator(device=a.device).manual_seed(seed*1000+j)
        if kind=='noise':
            z=torch.randn(a.shape,generator=rng,device=a.device,dtype=a.dtype)
        elif kind=='units':
            idx=torch.randperm(a.shape[1],generator=rng,device=a.device)[:a.shape[1]//8]
            z=torch.zeros_like(a)
            z[:,idx]=-a[:,idx]
        elif kind=='shuffle':
            order=torch.randperm(len(a),generator=rng,device=a.device)
            z=(u-a)[order]
        else:raise ValueError(kind)
        mag=(u-a).norm(dim=-1,keepdim=True)
        z=z*(mag/z.norm(dim=-1,keepdim=True).clamp_min(1e-20))
        torch.testing.assert_close(z.norm(dim=-1),mag.flatten(),rtol=1e-4,atol=1e-6)
        out.append((a+z,v))
    return out

def prepare(pair,band,context):
    cached_pair=cached(pair,band)
    cal,ref,audit,ref2=context
    for x,y in [(cal,ref),(audit,ref2)]:
        assert torch.equal(neutral(cached_pair,x),y)
    return cached_pair

def compare_worlds(pair,t,test,mods,fs,alpha,expected):
    """Production check. Single and permuted layouts use the original full computation."""
    b=pack(t,test,alpha.device)
    token=ids(test,alpha.device)
    detail={}
    for order in [[3,0,1,2],[0],[1],[2],[3]]:
        with write(mods,[(u,v[order]) for u,v in fs],alpha[order]):
            got=evaluate(pair,b,token,reps=len(order))
        diff=(torch.tensor(got['p'])-torch.tensor(expected['p'])[order]).abs()
        changed=(torch.tensor(got['top'])!=torch.tensor(expected['top'])[order])
        detail[str(order)]=dict(maxdiff=diff.max().item(),top=changed.sum().item(),mean=diff.mean().item())
        if len(order)==4:assert diff.max()<1e-5 and not changed.any()
        else:detail[str(order)]['single']=got
    return detail

def episode(m,pair,fast,t,context,check,lesson,device,config,rules,target=.01,
            formats=('transfer','near'),tol=.05,limit=13,verification=False,frozen=True,render=rows):
    cal,ref,audit,ref2=context
    train=render(t,lesson,['learn'])
    test=render(t,lesson,formats)+check
    study=pack(t,train,device)
    trial=pack(t,test,device),ids(test,device)
    base=evaluate(fast,*trial)
    assert all(base['top'][0]==row for row in base['top'])
    yield dict(lesson=lesson,train=train,test=test,base=base)
    signs=world_targets(train,device)
    band,branch=config
    mods=sites(pair[0],band,branch)
    gap,traces=capture(pair,study,ids(train,device),mods)
    pairs=geometry(traces,study.attention_mask)
    yield dict(teacher_gap=gap.tolist(),worlds=WORLDS,config=config)
    for rule in rules:
        core,_,arm=rule.partition('/')
        if ':' in core:
            fs=local_update(pairs,gap,signs,core)
        else:
            fs=factors(traces,study.attention_mask,gap,signs,core)
        if arm:fs=alternative(fs,pairs,arm,lesson['seed']*1000+lesson['index'])
        alpha,history,norm=match(fast,cal,ref,mods,fs,target,tol,limit)
        def apply(scales):
            with write(mods,fs,scales):
                kl=distance(fast,cal,ref).tolist()
                other=distance(fast,audit,ref2).tolist()
                out=evaluate(fast,*trial)
            return dict(kl=kl,audit=other,**out)
        result=apply(alpha)
        if verification and rule in (('full',) if verification is True else verification):
            result['batch']=compare_worlds(pair,t,test,mods,fs,alpha,result)
        if frozen:
            fixed=alpha.log().mean().exp().expand_as(alpha)
            result['frozen']=dict(scalar=fixed[0].item(),**apply(fixed))
        yield dict(rule=rule,norm=norm,alpha=alpha.tolist(),path=history,**result)
        del fs
    assert evaluate(fast,*trial)==base

def run(m,out,configs,rules=None,device='cuda',smoke=False):
    start=time.monotonic()
    pair,t,context,idx,check=setup(m,device)
    path=Path(out)/(m+'.development.txt')
    if rules is None:rules=recipes()
    with path.open('w') as f:
        def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=idx))
        for seed in (DEVS[:1] if smoke else DEVS):
            for config in configs:
                fast=prepare(pair,config[0],context)
                lesson=sample(seed,0,n=2 if smoke else 6)
                records=episode(m,pair,fast,t,context,check[:1] if smoke else check,lesson,device,config,
                    ['full','local:0.95:ce','local:0.95:ce/units'] if smoke else rules,
                    verification=seed==DEVS[0],limit=4 if smoke else 13)
                for d in records:
                    save(d)
                    if 'rule' in d:
                        print(m,seed,*config,d['rule'],'KL range',round(min(d['kl']),5),round(max(d['kl']),5),
                              'n',len(d['path']),'sec',round(time.monotonic()-start,1),flush=True)
                del fast,records
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    m,out,*args=sys.argv[1:]
    if 'smoke' in args:run(m,out,[('late','mlp')],device='cpu',smoke=True)
    else:run(m,out,[tuple(arg.split('-')) for arg in args])
