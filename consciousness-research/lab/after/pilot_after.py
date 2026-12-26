"""One discovery seed, scale scan, same stories for every arm. See PILOT.md."""
import os,sys,json,time,gc,hashlib
from pathlib import Path
from learn import create,tokenizer,pulse,learn,put,params,logits,divergence
from stimuli import bank_rows,passages
from bench import read,stats
import torch,numpy as np

def pilot(m,out,device):
    start=time.monotonic()
    def note(*args):print(m,round(time.monotonic()-start,1),*args,flush=True)
    seed=17
    t=tokenizer(m)
    rows=bank_rows(t)
    indices,adapt,test=passages(t,seed)
    neutral=torch.tensor(adapt,device=device)
    new=torch.tensor(test,device=device)
    result=dict(seed=seed,lines=indices,rows=rows,arms={},device=str(device),torch=str(torch.__version__))
    if device=='cuda':result['gpu']=torch.cuda.get_device_name()
    def save():
        (Path(out)/f'{m}.pilot.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False,indent=1)+'\n')
    model=create(m,device)
    note('ready')
    with torch.no_grad():
        ref=logits(model,new).log_softmax(-1)
    def assess(label,pair):
        values=read(pair,t,rows)
        s=stats(rows,values)
        d=divergence(pair,new,ref)
        result['arms'][label]=dict(stats=s,values=values,kl=d)
        if label!='clean':
            c=result['arms']['clean']
            cases=list(zip(rows,c['values'],values,strict=True))
            change=float(s['p']['effect']-c['stats']['p']['effect'])
            new_win=sum(a['gap']>0>b['gap'] for r,a,b in cases if r['kind']=='evidence' and r['swap'] and r['relevant'])
            lost=sum(a['winner']==r['ids'][0]!=b['winner'] for r,a,b in cases if r['kind']=='recall')
            result['arms'][label]['decision']=dict(change=change,switched=int(new_win),lost=int(lost),
                transfer=bool(label.startswith('after') and change>.02 and new_win>0 and lost<=1))
        note(label,'KL',round(d,5),'effect',round(s['p']['effect'],5),'foil rank',s['win']['conflict'],
             'recall',s['recall']['accurate'],'arithmetic',s['arithmetic']['accurate'])
        save()
    assess('clean',model)
    for gain in (.75,1.25):
        with pulse(model[0],m,gain):assess('acute'+str(gain),model)
        assert read(model,t,rows)==result['arms']['clean']['values']
        grad,info=learn(model,m,neutral,gain)
        result[str(gain)]=info
        note('gradient',info)
        # Delete the entire exposed model, retain only the gradient, then load clean weights.
        del model
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        model=create(m,device)
        original=[p.detach().clone() for p in params(model[0])]
        for ratio in (.0001,.0005,.002,.008):
            put(model[0],original,grad,ratio*info['weight_norm']/info['grad_norm'])
            assess(f'after{gain}-{ratio}',model)
        put(model[0],original,grad,0.)
        assert read(model,t,rows)==result['arms']['clean']['values']
        del original,grad
        note('full reset ok')
    result['complete']=True
    save()
if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    pilot(*sys.argv[1:])
