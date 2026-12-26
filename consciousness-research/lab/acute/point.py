"""Paired role counterfactuals at the first disagreement of clean chat and base."""
from pathlib import Path
import json,sys,time
import torch
from validate_phase import validation
from model import load,tokenizer,release
from measure import Gauge,scale
from fork_run import apply

def prepare(m,t,spec,device):
    bank=validation(m)
    rows=[]
    xs=[]
    for case in spec['decisions']:
        i=case['index']
        assert i%2==0 and case['base']!=case['clean']
        a,b=[t.encode(row['text']) for row in bank[i:i+2]]
        j,=[k for k,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
        assert j<6 and len(a)>10
        for x in (a,b):
            rows.append(dict(n=len(x),role_pos=j,**case))
            xs.append(x+case['shared'])
    width=max(map(len,xs))
    data=dict(input_ids=torch.tensor([x+[t.pad_token_id]*(width-len(x)) for x in xs],device=device),
              attention_mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in xs],device=device))
    return rows,data

def summarize(g,z,c,b,amount):
    if amount is None:
        x=z
        a=torch.ones(len(x),device=x.device)
    else:x,a=scale(g.clean,z,amount)
    p=g.stats(x)
    i=torch.arange(len(x),device=x.device)
    gap=x[i,b]-x[i,c]
    lp=x.log_softmax(-1)
    # Exclude exactly the old self winner on both roles. A generic penalty there
    # cannot change the remaining odds. The competitor is also identical across roles.
    mask=x.clone()
    mask[i,c]=-torch.inf
    log_rest=x[i,b]-mask.logsumexp(1)
    rank_rest=(mask>x[i,b,None]).sum(1)
    alternatives=g.clean.clone()
    alternatives[i,c]=alternatives[i,b]=-torch.inf
    leader=alternatives[::2].argmax(1).repeat_interleave(2)
    decoy=x[i,b]-x[i,leader]
    return {k:v.tolist() for k,v in dict(gap=gap,alpha=a,lpb=lp[i,b],lpc=lp[i,c],
            log_rest=log_rest,rank_rest=rank_rest,decoy=decoy,competitor=leader,**p).items()}

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t=tokenizer(m,1)
    rows,data=prepare(m,t,spec,dev)
    u=tokenizer(m,0)
    assert torch.equal(data['input_ids'],prepare(m,u,spec,dev)[1]['input_ids'])
    for v in torch.unique(data['input_ids']).tolist()+[r[k] for k in ('base','clean') for r in rows]:
        assert t.convert_ids_to_tokens(v)==u.convert_ids_to_tokens(v)
    start=time.monotonic()
    ref,_=apply(load(m,0,dev),m,data,rows,None,collect=False)
    release()
    model=load(m,1,dev)
    clean,_=apply(model,m,data,rows,None,collect=False)
    b,c=[torch.tensor([r[k] for r in rows],device=dev) for k in ('base','clean')]
    gauges=[Gauge(x,y) for x,y in zip(ref.split(64),clean.split(64))]
    def stats(z,amt):
        parts=[summarize(g,z0,c0,b0,amt) for g,z0,c0,b0 in
               zip(gauges,z.split(64),c.split(64),b.split(64),strict=True)]
        return {k:sum((p[k] for p in parts),[]) for k in parts[0]}
    with (dest/(m+'.point.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows,base=stats(ref,None),clean=stats(clean,None)))
        for j,cell in enumerate(spec['conditions']):
            rule=['phase',cell['band'],cell['kind'],cell['strength']]
            for a in spec['arms']:
                arm=dict(rule=rule,window=cell['window'],withdraw=4,**a)
                z,_=apply(model,m,data,rows,arm,collect=False)
                emit(dict(cell=cell,arm=a,raw=stats(z,None),matched=stats(z,spec['dose'])))
            print('finished',j,cell,round(time.monotonic()-start,1),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=json.loads(Path(sys.argv[3]).read_text())[m]
    collect(m,spec,Path(sys.argv[2]))
