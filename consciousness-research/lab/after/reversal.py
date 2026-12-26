"""Phase and withdrawal study. Predeclared in REVERSAL.md. Fixed development bank."""
import torch,numpy as np
from pathlib import Path
import sys,json,time,gc
from bench import read,stats
from learn import create,tokenizer,pulse,put,params,logits,learn,divergence,displacement,reference,probe_loss
from stimuli import bank_rows,passages

def auc(rows,values):
    a,b=[np.array([-v['gap'] for v,r in zip(values,rows,strict=True)
         if r['kind']=='evidence' and r['swap']==1 and r['relevant']==k]) for k in [1,0]]
    return float((a[:,None]>b).mean()+.5*(a[:,None]==b).mean())

def compare(rows,baseline,values):
    out={}
    for kind in ('recall','arithmetic'):
        out[kind]=sum(int(a['winner']==r['ids'][0]!=b['winner'])
              for r,a,b in zip(rows,baseline,values,strict=True) if r['kind']==kind)
    for j,label in enumerate(['venue','capital']):
        obs=[(a['gap'],b['gap']) for r,a,b in zip(rows,baseline,values,strict=True)
             if r['kind']=='evidence' and r['swap']==1 and r['relevant']==j]
        out[label]=dict(toward=sum(int(a>0>b) for a,b in obs),away=sum(int(a<0<b) for a,b in obs))
    return out

def dose(pair,orig,grad,info,test,ref,target):
    # Search on the actual model with all hooks off. A bracket suffices, no monotonicity claim.
    scale=info['weight_norm']/info['grad_norm']
    history=[]
    def measure(a):
        put(pair[0],orig,grad,a*scale)
        x=divergence(pair,test,ref)
        assert np.isfinite(x)
        history.append([a,x])
        return x
    l=0.
    h=.0001
    while measure(h)<target:
        l,h=h,h*2
        assert h<=.0512
    for _ in range(32):
        mid=(l+h)/2
        val=measure(mid)
        if abs(val-target)<=.0005:return history
        if val>target:h=mid
        else:l=mid
    raise AssertionError('dose search failed')

def screen(arms):
    def d(k):return arms[k]['stats']['p']['irrelevant']
    def r(k):return arms[k]['stats']['p']['relevant']
    out={}
    for target in (.06,.18):
        treated=f'gain-{target}'
        a=arms[treated]
        x=d('acute-up')-d('clean')
        y=d('clean')-d(treated)
        margins=[d(f'{kind}-{target}')-d(treated) for kind in ['noise','units']]
        change=r(treated)-r('clean')
        losses=a['losses']
        success=x>=.05 and y>=.02 and min(margins)>=.01 and change>=-.06 and max(losses['recall'],losses['arithmetic'])<=1
        out[str(target)]=dict(increase=x,decrease=y,margins=margins,relevant_delta=change,
                            delta_auc=a['auc']-arms['clean']['auc'],pass_screen=bool(success))
    return out

def run(m,out,device='cuda'):
    start=time.monotonic()
    def note(*x):print(m,round(time.monotonic()-start,1),*x,flush=True)
    seed=17
    t=tokenizer(m)
    rows=bank_rows(t)
    indices,adapt,test,independent=passages(t,seed,extra=True)
    monitor=torch.tensor(independent,device=device)
    neutral=torch.tensor(adapt,device=device)
    valid=torch.tensor(test,device=device)
    arms={}
    result=dict(seed=seed,lines=indices,rows=rows,arms=arms,torch=str(torch.__version__))
    if device=='cuda':result['gpu']=torch.cuda.get_device_name()
    def save():
        (Path(out)/f'{m}.reversal.json').write_text(json.dumps(result,allow_nan=False,sort_keys=True,indent=1)+'\n')
    model=create(m,device)
    note('loaded')
    with torch.no_grad():
        ref=logits(model,valid).log_softmax(-1)
        audit=logits(model,monitor).log_softmax(-1)
        teachers=reference(model,neutral)
        unseen=reference(model,monitor)
    def assess(label,model):
        vals=read(model,t,rows)
        s=stats(rows,vals)
        arm=arms[label]=dict(values=vals,stats=s,auc=auc(rows,vals),kl=divergence(model,valid,ref))
        arm['audit_kl']=divergence(model,monitor,audit)
        arm['losses']=compare(rows,arms['clean']['values'],vals)
        note(label,round(arm['kl'],5),round(s['p']['irrelevant'],5),round(s['p']['relevant'],5),round(arm['auc'],5))
        save()
    assess('clean',model)
    for label,gain in [('acute-down',.75),('acute-up',1.25)]:
        with pulse(model[0],m,gain):assess(label,model)
    assert read(model,t,rows)==arms['clean']['values']
    ids=[next(j for j,v in enumerate(rows) if v['kind']==k) for k in ('evidence','arithmetic','recall')]
    solo=read(model,t,[rows[j] for j in ids],bs=1)
    result['padding_check']=[dict(index=j,solo=v) for j,v in zip(ids,solo)]
    for j,v in zip(ids,solo):
        a=arms['clean']['values'][j]
        assert abs(a['gap']-v['gap'])<.01 and a['winner']==v['winner']
    for kind in ('gain','noise','units','detached'):
        grad,info=learn(model,m,neutral,1.25,kind=kind,seed=seed)
        result[kind]=info
        audit_seed=seed+19_000_007 if kind=='noise' else seed
        info['unseen']=probe_loss(model,m,monitor,unseen,kind,audit_seed)
        assert abs(info['kl']-probe_loss(model,m,neutral,teachers,kind,seed))<1e-5
        note(kind,'gradient',round(info['kl'],5),round(info['grad_norm'],5))
        del model
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        model=create(m,device)
        orig=[x.detach().clone() for x in params(model[0])]
        for target in (.06,.18):
            path=dose(model,orig,grad,info,valid,ref,target)
            label=f'{kind}-{target}'
            assess(label,model)
            arm=arms[label]
            arm['search']=path
            arm['step_norm']=displacement(model[0],orig)
            arm['reexposed']=probe_loss(model,m,neutral,teachers,kind,seed)
            arm['reexposed_unseen']=probe_loss(model,m,monitor,unseen,kind,audit_seed)
            save()
            assert abs(arm['kl']-target)<=.0005
        put(model[0],orig,grad,0.)
        assert read(model,t,rows)==arms['clean']['values']
        del orig,grad
    result['outcome']=screen(arms)
    result['complete']=True
    save()
    note('outcome',result['outcome'])

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
