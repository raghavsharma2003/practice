"""Generate short notes, then run four identically scored fresh answer passes."""
from pathlib import Path
from collections import defaultdict
import sys,time,json
import numpy as np
import torch
from reason_inputs import partition,build,neutral,digest,trim,ordinary,ARMS
from relay import greedy,load,tokenizer

def letters(t):
    a,b=[ordinary(t,v) for v in 'AB']
    assert len(a)==len(b)==1 and t.decode(a)=='A' and t.decode(b)=='B'
    return a+b

def name(s):return f"{s['m']}.{s['mode']}.{s['part']}.think"

def prepare(t,s,generate):
    notes,queries,stops,close=build(t,s)
    source={'background':neutral(t),'notes':list(notes.values())}
    generated={k:generate(k,v) for k,v in source.items()}
    trimmed={}
    same={}
    for k,examples in source.items():
        out=[]
        for ids,y in zip(examples,generated[k],strict=True):
            assert len(y)==s['limit'] and all(type(i)==int and 0<=i<len(t) for i in y)
            assert same.setdefault(tuple(ids),y)==y
            out.append(trim(y,stops,close))
        trimmed[k]=out
    pool=[j for ids,_ in trimmed['background'] for j in ids]
    assert pool and not stops.intersection(pool)
    text=dict(zip(notes,trimmed['notes'],strict=True))
    batches=defaultdict(list)
    for q in queries:
        ids,ending=text[q.task]
        assert stops.isdisjoint(ids) and stops.isdisjoint(q.copy)
        key=[q.entry,q.swap,q.flip,q.target]
        for arm,x in zip(ARMS,q.choices(ids,pool),strict=True):
            w=256 if arm=='direct' else s['final']
            assert 0<len(x)<=w
            batches[w].append(([*key,arm],x,digest(x),len(ids),ending))
    return batches

def report(net,w,t,slot,width,batch,opts,dev):
    ids=np.full((batch,width),t.pad_token_id,dtype=np.int64)
    mask=np.zeros_like(ids)
    for i in range(batch):
        row=slot[i%len(slot)]
        ids[i,-len(row):]=row
        mask[i,-len(row):]=1
    x,a=[torch.tensor(v,device=dev) for v in (ids,mask)]
    h=net(input_ids=x,attention_mask=a,position_ids=(a.cumsum(1)-1).clamp_min(0),use_cache=False).last_hidden_state
    z=h[:,-1].contiguous().float()@w.T
    assert torch.isfinite(z).all()
    best=z.argmax(1)
    scores=torch.cat((z[:,opts],z.amax(1,keepdim=True)),1).double()
    norm=torch.logsumexp(z.double(),1)
    result=[dict(z=r,best=i,logsum=v) for r,i,v in zip(scores.tolist(),best.tolist(),norm.tolist(),strict=True)]
    assert all(result[i]==result[i%len(slot)] for i in range(batch))
    return result[:len(slot)]

def sections(n,batch,reverse):
    ids=np.arange(n)
    if reverse:ids=np.roll(ids[::-1],batch//2)
    for j in range(0,n,batch):yield ids[j:j+batch].tolist()

def execute(x,step,size,reverse,tag):
    out=[None]*len(x)
    for k,ix in enumerate(sections(len(x),size,reverse)):
        answers=step([x[j] for j in ix])
        for i,y in zip(ix,answers,strict=True):
            assert out[i] is None
            out[i]=y
        if k%10==0:print(tag,k+1,len(x),round(time.monotonic()-started,1),flush=True)
    assert all(y is not None for y in out)
    return out

@torch.inference_mode()
def collect(s,folder,rev):
    global started
    m=s['m']
    torch.manual_seed(8876)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cpu' if m in 'gq' else 'cuda'
    t=tokenizer(m,1)
    opts=letters(t)
    model=load(m,1,dev)
    started=time.monotonic()
    with (folder/(name(s)+'.txt')).open('x') as f:
        def put(row):print(json.dumps(row,allow_nan=False,separators=(',',':')),file=f)
        put(dict(spec=s,letters=opts))
        def generate(tag,x):
            def step(rows):return greedy(model,t,dict(s,length=s['limit']),rows,dev)
            out=execute(x,step,s['batch'],rev,tag)
            put(dict(kind=tag,prompts=list(map(digest,x)),ids=out))
            f.flush()
            return out
        batches=prepare(t,s,generate)
        for width,entries in batches.items():
            def step(rows):return report(*model,t,rows,width,s['batch'],opts,dev)
            records=execute([r[1] for r in entries],step,s['batch'],rev,'report'+str(width))
            seen={}
            for (key,ids,h,n,ending),y in zip(entries,records,strict=True):
                assert seen.setdefault(h,y)==y
                put(dict(key=key,sha=h,length=len(ids),used=n,end=ending,**y))
            f.flush()
        put(dict(complete=True,requests=sum(map(len,batches.values()))))

if __name__=='__main__':
    m,mode,k,path,*flags=sys.argv[1:]
    assert flags in ([],['reverse'])
    collect(partition(m,mode,int(k)),Path(path),bool(flags))
