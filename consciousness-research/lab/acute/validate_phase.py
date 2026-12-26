"""Screen for generalization across retired rows. Neither bank is fresh confirmation."""
import json,time,sys
from pathlib import Path
import torch
from model import inputs,load,run,release
from interviews import pairs,validate
from held import arms
from measure import Gauge,scale
from archive import compact,crossed
from reuse import transmission
from ability import tasks,check,scores,report

def evidence(items,z):
    assert len(z)==5
    out=[]
    for offset,v in zip([None,0,1,2,3],z,strict=True):
        key=torch.tensor([row['targets'][offset or 0] for row in items],device=v.device)
        out.append(dict(answer=key.tolist(),winner=v.argmax(1).tolist(),
            prob=v.double().softmax(1)[torch.arange(len(key),device=v.device),key].tolist()))
    return out

def condense(g,z,d):
    v=compact(g,z,d)
    return {k:v[k] for k in ('gain','h2','winner','changed','kl','alpha')}

def validation(m):return [r for r in pairs(m) if r['id']%8 not in [0,4]]

@torch.inference_mode()
def collect(m,folder,spec,device='cuda'):
    start=time.monotonic()
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=validation(m)
    t,b,eq=inputs(m,rows,device)
    validate(t,rows,576)
    assert all(eq)
    ref=run(load(m,0,device),m,b).cpu()
    release()
    model=load(m,1,device)
    c=run(model,m,b)
    g=[Gauge(x.to(device),y) for x,y in zip(ref.split(64),c.split(64))]
    items=list(tasks(m,'plain',distinct=True))
    check(t,items)
    _,v,_=inputs(m,items,device)
    cap=[report(model,m,v,items,swap=i) for i in range(4)]
    questions,results=transmission(model,m,t,device)
    with (folder/(m+'.validate.txt')).open('x') as f:
        def emit(data):print(json.dumps(data,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows,base=ref.argmax(1).tolist(),clean=c.argmax(1).tolist(),
            items=items,tasks=[scores(x,items,i) for i,x in enumerate(cap)],
            probes=questions,reuse=evidence(questions,results)))
        for rule in spec['rules']:
            for arm,kind,seed in arms(spec['seeds']):
                z=run(model,m,b,rule,kind,seed)
                rec=dict(rule=rule,arm=arm)
                for dose in [None]+spec['doses']:
                    parts=[condense(g0,v0,dose) for g0,v0 in zip(g,z.split(64),strict=True)]
                    rec[str(dose)]={k:sum((r[k] for r in parts),[]) for k in parts[0]}
                    if kind is None and dose:
                        parts=[condense(g0,crossed(g0,v0),dose) for g0,v0 in zip(g,z.split(64),strict=True)]
                        rec['other'+str(dose)]=sum((r['gain'] for r in parts),[])
                if kind is None:
                    q,y=transmission(model,m,t,device,rule)
                    assert q==questions
                    rec['reuse']=evidence(q,y)
                    task=[report(model,m,v,items,rule,swap=i) for i in range(4)]
                    rec['tasks']={'raw':[scores(x,items,i) for i,x in enumerate(task)]}
                    for dose in spec['doses']:
                        rec['tasks'][str(dose)]=[scores(scale(a,x,dose)[0],items,i)
                                                  for i,(a,x) in enumerate(zip(cap,task,strict=True))]
                emit(rec)
                print(rule,arm,round(time.monotonic()-start,1),flush=True)
        emit({'complete':True})

if __name__=='__main__':
    m=sys.argv[1]
    collect(m,Path(sys.argv[2]),json.loads(Path(sys.argv[3] if len(sys.argv)>3 else 'VALIDATE.json').read_text())[m])
