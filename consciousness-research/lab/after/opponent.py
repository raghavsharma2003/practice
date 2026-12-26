"""Observe the effects while active and after ordinary, unlabeled language learning."""
import sys,json,time,gc
from pathlib import Path
import torch
from learn import create,tokenizer,pulse,params,put,logits,divergence,displacement,norm
from stimuli import passages,bank_rows
from bench import read
from reversal import compare
from ordinary import language,separate,match
from opposition import score

def run(m,out,device='cuda',seed=17,bank='dev'):
    start=time.monotonic()
    def note(*x):print(m,round(time.monotonic()-start,1),*x,flush=True)
    t=tokenizer(m)
    rows=bank_rows(t,bank)
    indices,*text=passages(t,seed,bank=bank,extra=True)
    assert len(set(indices))==16
    data,cal,audit=[torch.tensor(x,device=device) for x in text]
    arms,methods={},{}
    doc=dict(m=m,seed=seed,bank=bank,rows=rows,lines=indices,torch=str(torch.__version__),
             arms=arms,methods=methods)
    if device=='cuda':doc['gpu']=torch.cuda.get_device_name()
    def save():
        f=Path(out)/f'{m}.{bank}.{seed}.opponent.json'
        f.write_text(json.dumps(doc,allow_nan=False,sort_keys=True,indent=1)+'\n')
    pair=create(m,device)
    note('loaded')
    doc['weight_norm']=norm(params(pair[0]))
    with torch.no_grad():
        ref=logits(pair,cal).log_softmax(-1)
        monitor=logits(pair,audit).log_softmax(-1)
    def assess(label):
        v=read(pair,t,rows)
        a=arms[label]=dict(values=v,kl=divergence(pair,cal,ref),audit_kl=divergence(pair,audit,monitor))
        a['losses']=compare(rows,arms['clean']['values'],v)
        note(label,round(a['kl'],6),a['losses']['venue'])
        return a
    base=assess('clean')
    base['train_nll']=language(pair,m,data,'gain',0,seed)
    base['audit_nll']=language(pair,m,audit,'gain',0,seed)
    signs=[('+',1),('-',-1)]
    for s,i in signs:
        with pulse(pair[0],m,1+.25*i):assess('acute'+s)
    save()
    for kind in ('gain','noise','units','detached'):
        assert read(pair,t,rows)==base['values']
        grads,training=[],{}
        for s,i in signs:
            g,training[s]=language(pair,m,data,kind,i,seed,True)
            grads.append(g)
            del g
        doc[kind]=training
        note(kind,training)
        del pair
        gc.collect()
        if device=='cuda':torch.cuda.empty_cache()
        pair=create(m,device)
        orig=[x.detach().clone() for x in params(pair[0])]
        path=match(pair,orig,grads,cal)
        trials=[(kind,path[-1][0])]
        if kind!='gain':trials.append((kind+'-rate',methods['gain']['rate']))
        for label,rate in trials:
            met=methods[label]=dict(rate=rate,kl=separate(pair,orig,grads,cal,rate),
                                  audit=separate(pair,orig,grads,audit,rate))
            if label==kind:
                met['search']=path
                assert abs(met['kl']-.005)<=.00005
            for j,(s,i) in enumerate(signs):
                put(pair[0],orig,grads[j],rate)
                a=assess(label+s)
                a['step_norm']=displacement(pair[0],orig)
                a['reexposed_train_nll']=language(pair,m,data,kind,i,seed)
                a['train_nll']=language(pair,m,data,'gain',0,seed)
                a['audit_nll']=language(pair,m,audit,'gain',0,seed)
            save()
        put(pair[0],orig,grads[0],0.)
        del orig,grads
    assert read(pair,t,rows)==base['values']
    doc['result']=score(doc)
    doc['complete']=True
    save()
    note('lead',doc['result']['lead'])

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
