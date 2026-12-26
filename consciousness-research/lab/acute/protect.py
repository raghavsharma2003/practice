"""Qwen only. Reject failed neutral tasks before re-running all ceiling checks."""
import sys,json,time,gzip
from pathlib import Path
import torch
from model import tokenizer,load
from reuse import transmission
from capacity_run import plan,collect
from capacity_stats import valid,thresholds
from measure import scale

def orders():
    # Retain the failed setting as a positive control for the error.
    yield 6,'early','branch'
    for op in ['branch','gate']:
        for k in ([6,8,13] if op=='branch' else [6,8]):
            for band in ['early','all','middle','body','late']:
                if op=='branch' and band=='early':continue
                yield k,band,op

def config(i):
    k,band,op=list(orders())[i]
    spec=plan('R')
    spec['rule']=['past'+str(k),band,op]
    return spec

def qualifies(spec,items,clean,trial):
    ref=thresholds(items,clean)
    ok=[]
    for dose in spec['doses']:
        if all(valid(thresholds(items,v[q]),ref) for v in trial for q in ['raw',str(dose)]):ok.append(dose)
    return ok

def details(t,z,ref,items,j):
    lp=ref.double().log_softmax(1)
    target=torch.tensor([r['targets'][j] for r in items],device=z.device)
    ix=torch.arange(len(z),device=z.device)
    one=t.encode(items[0]['text']+'1')[-1]
    assert t.decode([one])=='1'
    def gap(v):return (v[ix,target]-v[:,one])[:16].tolist()
    diagnostic=dict(clean=gap(ref),raw=gap(z),kl=(lp.exp()*(lp-z.double().log_softmax(1))).sum(1)[:16].tolist())
    result=dict(raw=z.argmax(1).tolist())
    for dose in plan('R')['doses']:
        x,a=scale(ref,z,dose)
        result[str(dose)]=x.argmax(1).tolist()
        diagnostic[str(dose)]=dict(alpha=a[:16].tolist(),gap=gap(x))
    return result,diagnostic

@torch.inference_mode()
def screen(m,folder):
    dev='cuda' if m=='R' else 'cpu'
    t=tokenizer(m,1)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    net=load(m,1,dev)
    start=time.monotonic()
    with (folder/(m+'.protect.txt')).open('x') as f:
        def emit(v):print(json.dumps(v,allow_nan=False,separators=(',',':')),file=f,flush=True)
        items,z=transmission(net,m,t,dev)
        clean=[r.argmax(1).tolist() for r in z]
        emit(dict(model=m,items=items,clean=clean))
        selected=[]
        for i,key in enumerate(orders()):
            spec=config(i)
            trial=[]
            for h in spec['levels'][:3]:
                arm=spec['rule']+[h]
                v,observed=transmission(net,m,t,dev,arm)
                assert items==v
                res={}
                notes=[]
                for j,c,w in zip([0,0,1,2,3],z,observed,strict=True):
                    tops,note=details(t,w,c,items,j)
                    for k,y in tops.items():res.setdefault(k,[]).append(y)
                    notes.append(note)
                trial.append(res)
                emit(dict(i=i,arm=arm,result=res,details=notes))
                if dev=='cpu':break
            doses=qualifies(spec,items,clean,trial)
            if doses:selected.append(i)
            print('screen',i,key,doses,round(time.monotonic()-start,1),flush=True)
            if dev=='cpu':break
        emit(dict(selected=selected,complete=True))
    if dev=='cuda':
        del z,observed
        for i in selected:
            collect(m,config(i),folder,loaded=net)
            (folder/(m+'.capacity.txt')).rename(folder/(m+'.safe'+str(i)+'.txt'))

if __name__=='__main__':
    assert len(set(orders()))==len(list(orders()))==23
    if len(sys.argv)==1:
        for i in range(23):print(i,config(i)['rule'])
    else:screen(sys.argv[1],Path(sys.argv[2]))
