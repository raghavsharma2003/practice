"""Four independently supervised copies per task. Plans and gates in LEARNING.md."""
import json,time,sys,os
from pathlib import Path
import torch
from learn import tokenizer,create
from download import root
from record import WORLDS,rows,sample
from sign_run import pack
from stimuli import passages,bank_rows
from plasticity import sites,last,capture,factors,length,write

RULES='full ordinary fullflat flat root center dual response balance burst shrink ridge1 ridge0.1 ridge0.01 both trace tracecenter fullcenter'.split()
SITES=[('late','mlp'),('middle','mlp'),('late','routing'),('middle','routing')]
DEVS=(37,71,89)

def load_model(m,device):
    if m not in 'HR':return create(m,device)
    from transformers import Gemma3ForConditionalGeneration,Qwen3_5ForConditionalGeneration
    cls=Gemma3ForConditionalGeneration if m=='H' else Qwen3_5ForConditionalGeneration
    model,info=cls.from_pretrained(root/(m+'1'),dtype=torch.bfloat16,
        attn_implementation='sdpa',output_loading_info=True,local_files_only=True)
    for k in ('missing_keys','mismatched_keys','error_msgs'):assert not info.get(k),(k,str(info[k])[:300])
    net,head=model.model.language_model,model.lm_head
    assert getattr(net.config,'final_logit_softcapping',None) is None and head.bias is None
    for obj in (net,head):obj.requires_grad_(False).eval().to(device)
    return net,head

def world_targets(train,device):
    assert all(r['kind']=='learn' and r['role'] in [0,1] for r in train)
    return torch.tensor([[w[r['role']] for r in train] for w in WORLDS],device=device,dtype=torch.float)

@torch.no_grad()
def evaluate(pair,b,ids,reps=4):
    net,head=pair
    x={k:v.repeat(reps,1) for k,v in b.items()}
    h=last(net(**x,use_cache=False).last_hidden_state,x['attention_mask'])
    logits=head(h).float()
    z=logits.gather(1,ids.repeat(reps,1))
    prob=(z-logits.logsumexp(-1,keepdim=True)).exp()
    return dict(p=prob.view(reps,-1,2).tolist(),top=logits.argmax(-1).view(reps,-1).tolist())

@torch.no_grad()
def neutral(pair,tokens):
    net,head=pair
    h=net(input_ids=tokens.repeat(4,1),use_cache=False).last_hidden_state
    return head(h[:,7::8]).float().log_softmax(-1).view(4,-1,head.out_features)

@torch.no_grad()
def distance(pair,b,ref):
    x=neutral(pair,b)
    return (ref.exp()*(ref-x)).sum(-1).mean(-1).clamp_min(0)

def match(pair,cal,ref,mods,fs,target=.01,tol=.05,max_iter=13):
    unit=1/length(fs)
    mag=torch.ones_like(unit)
    lo,best=torch.zeros_like(mag),torch.zeros_like(mag)
    hi,loss=torch.full_like(mag,float('inf')),torch.full_like(mag,float('inf'))
    history=[]
    for _ in range(max_iter):
        with write(mods,fs,mag*unit):
            kl=distance(pair,cal,ref)
        assert kl.isfinite().all() and unit.isfinite().all()
        err=(kl/target-1).abs()
        best=torch.where(err<loss,mag,best)
        loss=torch.minimum(loss,err)
        history.append(torch.stack([mag,kl]))
        if loss.max()<=tol:break
        lo=torch.where(kl<target,mag,lo)
        hi=torch.where(kl>=target,mag,hi)
        approx=mag*(target/kl.clamp_min(1e-10)).sqrt().clamp(.07,15)
        inside=(approx>lo)&(approx<hi)
        mag=torch.where(inside,approx,(lo+hi)/2)
        mag=torch.where(loss<=tol,best,mag)
    return best*unit,torch.stack(history).tolist(),best.tolist()

def ids(rs,device):
    return torch.tensor([r['ids'] for r in rs],device=device)

def setup(m,device,held=False):
    t=tokenizer(m)
    pair=load_model(m,device)
    idx,_,cal,aud=passages(t,17,width=48,extra=True)
    cal,aud=[torch.as_tensor(a,device=device) for a in (cal,aud)]
    check=[r for r in bank_rows(t,'held' if held else 'dev') if r['kind']!='evidence']
    return pair,t,(cal,neutral(pair,cal),aud,neutral(pair,aud)),idx[8:],check

def episode(m,pair,t,context,check,lesson,device,config,rules,target=.01,
            formats=('transfer','near'),tol=.05,limit=13):
    cal,ref,audit,ref2=context
    train=rows(t,lesson,['learn'])
    test=rows(t,lesson,formats)+check
    study=pack(t,train,device)
    trial=pack(t,test,device),ids(test,device)
    base=evaluate(pair,*trial)
    assert all(base['top'][0]==row for row in base['top'])
    yield dict(lesson=lesson,train=train,test=test,base=base)
    signs=world_targets(train,device)
    band,branch=config
    mods=sites(pair[0],band,branch)
    gap,traces=capture(pair,study,ids(train,device),mods)
    yield dict(teacher_gap=gap.tolist(),worlds=WORLDS,config=config)
    for rule in rules:
        fs=factors(traces,study.attention_mask,gap,signs,rule)
        alpha,history,norm=match(pair,cal,ref,mods,fs,target,tol,limit)
        with write(mods,fs,alpha):
            kl=distance(pair,cal,ref).tolist()
            other=distance(pair,audit,ref2).tolist()
            out=evaluate(pair,*trial)
        yield dict(rule=rule,norm=norm,alpha=alpha.tolist(),path=history,kl=kl,audit=other,**out)
        del fs
    assert evaluate(pair,*trial)==base

def dev(m,out,device='cuda',smoke=False):
    start=time.monotonic()
    pair,t,context,idx,check=setup(m,device)
    path=Path(out)/(m+'.development.txt')
    with path.open('w') as f:
        def save(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,torch=str(torch.__version__),calibration_and_audit=idx))
        for seed in (DEVS[:1] if smoke else DEVS):
            for config in (SITES[:1] if smoke else SITES):
                lesson=sample(seed,0,n=2 if smoke else 6)
                records=episode(m,pair,t,context,check[:1] if smoke else check,lesson,device,config,
                    ['full','ridge0.1'] if smoke else RULES,limit=4 if smoke else 13)
                for d in records:
                    save(d)
                    if 'rule' in d:
                        print(m,seed,*config,d['rule'],'KL range',round(min(d['kl']),5),round(max(d['kl']),5),
                              'n',len(d['path']),'sec',round(time.monotonic()-start,1),flush=True)
        save({'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    dev(*sys.argv[1:])
