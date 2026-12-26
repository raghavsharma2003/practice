"""One locked evaluation, separately archived single-world and batch outputs.

Requires a reviewed study specification before use. All trial outcomes are downstream
of the write. Training and calibration cannot see test results.
"""
import json,time,sys,hashlib
from pathlib import Path
from functools import partial
import torch
from learning import evaluate,ids,world_targets,neutral,distance,match,setup
from plasticity import capture,sites,write,factors,length
from competitive import geometry,local_update
from more_learning import alternative,prepare
from exposure import lessons
from record import sample,WORLDS
from sign_run import pack
from stimuli import passages

def backgrounds(pair,t,device):
    # Add two disjoint sets of eight passages to the original calibration/audit split.
    line1,first,cal,audit=passages(t,101,width=48,bank='held',extra=True)
    line2,second,_,_=passages(t,1009,width=48,bank='held',extra=True)
    lines=[line1[8:12]+line1[:8],line1[12:]+line2[:8]]
    assert len(set(lines[0]+lines[1]))==24
    def concat(a,b):return torch.cat([torch.as_tensor(x,device=device) for x in (a,b)])
    c,a=concat(cal,first),concat(audit,second)
    return (c,neutral(pair,c),a,neutral(pair,a)),lines

def tune(fast,cal,ref,modules,fs,dose):
    alpha,path,norm=match(fast,cal,ref,modules,fs,dose,tol=.025,max_iter=18)
    current=torch.tensor(norm,device=cal.device)
    best=torch.tensor(path,device=cal.device)[:,1].div(dose).sub(1).abs().amin(0)
    if best.max()>.04:
        # A staircase can defeat bisection. Try a fixed fine neighborhood. No trial labels.
        unit=1/length(fs)
        start=current.clone()
        for radius in [.002,.005,.01,.015,.025,.035,.05,.07,.10,.14]:
            for direction in [-1,1]:
                candidate=start*(1+radius*direction)
                with write(modules,fs,candidate*unit):
                    kl=distance(fast,cal,ref)
                assert kl.isfinite().all()
                err=(kl/dose-1).abs()
                path.append(torch.stack([candidate,kl]).tolist())
                current=torch.where(err<best,candidate,current)
                best=torch.minimum(err,best)
            if best.max()<=.04:break
        alpha=current*unit
        norm=current.tolist()
    return alpha,path,norm

def single_outputs(pair,fast,trial,modules,fs,alpha):
    rows=[]
    for w in range(4):
        with write(modules,[(u,v[w:w+1]) for u,v in fs],alpha[w:w+1]):
            rows.append(evaluate(fast,*trial,reps=1))
    return {k:[r[k][0] for r in rows] for k in ('p','top')}

def teach(pair,t,lesson,device,config,schedule):
    train=lessons(t,lesson,['learn'],schedule=schedule)
    study=pack(t,train,device)
    signs=world_targets(train,device)
    modules=sites(pair[0],*config)
    gap,traces=capture(pair,study,ids(train,device),modules)
    raw=geometry(traces,study.attention_mask)
    def build(rule):
        core,_,arm=rule.partition('/')
        if ':' in core:fs=local_update(raw,gap,signs,core)
        else:fs=factors(traces,study.attention_mask,gap,signs,core)
        if arm:fs=alternative(fs,raw,arm,lesson['seed']*1000+lesson['index'])
        return fs
    return train,gap,modules,build

def confirm(spec,pair,t,context,check,lesson,device):
    cal,ref,audit,ref2=context
    cfg=(spec['band'],spec['site'])
    fast=prepare(pair,cfg[0],context)
    train,gap,modules,build=teach(pair,t,lesson,device,cfg,spec['schedule'])
    test=lessons(t,lesson,['transfer','near','open'])+check
    trial=pack(t,test,device),ids(test,device)
    base=evaluate(fast,*trial,reps=1)
    batch_base=evaluate(fast,*trial)
    yield dict(lesson=lesson,train=train,test=test,base=base,batch_base=batch_base,
               teacher_gap=gap.tolist(),worlds=WORLDS)
    for rule in spec['arms']:
        fs=build(rule)
        alpha,path,norm=tune(fast,cal,ref,modules,fs,spec['dose'])
        with write(modules,fs,alpha):
            kl=distance(fast,cal,ref).tolist()
            audit_kl=distance(fast,audit,ref2).tolist()
            batch=evaluate(fast,*trial)
        primary=single_outputs(pair,fast,trial,modules,fs,alpha)
        shared=alpha.log().mean().exp().expand_as(alpha)
        with write(modules,fs,shared):
            fixed=dict(kl=distance(fast,cal,ref).tolist(),audit=distance(fast,audit,ref2).tolist())
        fixed.update(single_outputs(pair,fast,trial,modules,fs,shared))
        yield dict(rule=rule,alpha=alpha.tolist(),path=path,norm=norm,kl=kl,audit=audit_kl,
                   batch=batch,frozen=fixed,**primary)
        del fs
    assert evaluate(fast,*trial,reps=1)==base and evaluate(fast,*trial)==batch_base

def run(m,out,lock):
    start=time.monotonic()
    device='cuda'
    raw=Path(lock).read_bytes()
    spec=json.loads(raw)
    assert m in spec['models'] and spec['locked'] is True
    spec['dose']=spec['doses'][m]
    pair,t,old,_,check=setup(m,device,held=True)
    del old
    context,lines=backgrounds(pair,t,device)
    with (Path(out)/(m+'.confirm.txt')).open('x') as f:
        def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=lines,
                  lock=hashlib.sha256(raw).hexdigest()))
        for seed in spec['seeds']:
            for j in range(spec['count']):
                lesson=sample(seed,j,True)
                for d in confirm(spec,pair,t,context,check,lesson,device):save(d)
                print(m,seed,j,'seconds',round(time.monotonic()-start,1),flush=True)
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
