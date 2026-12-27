"""Tighten adaptive erasure bounds at the exact same fresh one-turn calls."""
import gzip,json,time,sys
from collections import deque
from pathlib import Path

from relay import tokenize,controls,greedy,slabs,load,tokenizer
from recurrence import roster

def encode(r):
    return json.dumps(r,separators=(',',':'),allow_nan=False)

def input_path(m,seed):
    return Path('control_inputs')/f'{m}.{seed}.json.gz'

def snapshot(m,seed):
    from recurrence_coverage import load as graph_bank
    from recurrence_stats import ROOT,stem
    graphs,known=graph_bank(m,seed,8)
    with gzip.open(ROOT/(stem(m,seed,8)+'txt.gz'),'rt') as f:
        next(f)
        first=json.loads(next(f))
        assert first['level']==0
    r=dict(model=m,seed=seed,initial=first['ids'],generated=[v[:8] for v in first['generated']],
           triples=[[*k,v] for k,v in sorted(known.items())])
    return (encode(r)+'\n').encode()

def export(m,seed,check=False):
    payload=snapshot(m,seed)
    path=input_path(m,seed)
    if check:
        assert gzip.decompress(path.read_bytes())==payload
    else:
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(gzip.compress(payload,mtime=0))
    print('verified' if check else 'prepared',path,len(payload))

def wanted(bank,pair,known):
    """Missing single-branch triples in increasing paired distance."""
    todo=deque([(0,*pair)] if pair[0]!=pair[1] else [])
    visited=set(todo)
    while todo:
        a,c,f=todo.popleft()
        for b in range(3):
            if a==b:continue
            keys=[(bank[a],text,bank[b]) for text in (c,f)]
            for key in keys:
                if key not in known:yield key
            if not all(z in known for z in keys):continue
            u,v=(known[z] for z in keys)
            state=b,u,v
            if u!=v and state not in visited:
                visited.add(state)
                todo.append(state)

def schedule(cells,starts,known,evaluate,*,waves=64,cap=24576,per=1024,chunk=128):
    assert len(cells)==len(starts)
    budget=[per]*len(cells)
    for step in range(1,waves+1):
        if not cap:break
        work={}
        batch=[min(b,chunk) for b in budget]
        requests=[wanted(r['bank'],a,known) for r,a in zip(cells,starts,strict=True)]
        while cap and any(batch):
            for i,req in enumerate(requests):
                if not cap:break
                if not batch[i]:continue
                for key in req:
                    if key in work:continue
                    assert key not in known
                    work[key]=i
                    batch[i]-=1
                    budget[i]-=1
                    cap-=1
                    break
                else:batch[i]=0
        if not work:break
        labels=list(work.values())
        answers=evaluate(step,list(work),labels)
        for k,v in zip(work,answers,strict=True):
            assert k not in known
            known[k]=v
    return known

def run(m,seed,t,frame,call):
    cfg,cells=roster(m,seed,8)
    assert frame['model']==m and frame['seed']==seed
    cfg.update(length=8)
    seen={}
    stop=controls(t)
    vocab=len(t)
    def obtain(step,triples,owners):
        rows=[dict(arm='C',bank=[prev,q]) for prev,_,q in triples]
        inputs=tokenize(t,m,rows,1,[v for _,v,_ in triples],cfg)
        if step==0:assert inputs==frame['initial']
        y=call(step,inputs,owners,cfg)
        if step==0:assert y==frame['generated']
        data=[]
        for x,z in zip(inputs,y,strict=True):
            assert len(z)==8 and all(type(i)==int and 0<=i<vocab for i in z)
            assert seen.setdefault(tuple(x),z)==z
            k=next((i for i,v in enumerate(z) if v in stop),8)
            data.append(t.decode(z[:k],clean_up_tokenization_spaces=False))
        return data
    intro=[(r['start'],s,r['bank'][0]) for r in cells for s in r['pair']]
    a=obtain(0,intro,[])
    known={(u,v,q):s for u,v,q,s in frame['triples']}
    assert len(known)==len(frame['triples'])
    starts=list(zip(a[::2],a[1::2],strict=True))
    return schedule(cells,starts,known,obtain)

def prepare(m,seed):
    return json.loads(gzip.decompress(input_path(m,seed).read_bytes()))

def collect(m,seed,folder,reverse):
    import torch
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cuda' if m in 'HR' else 'cpu'
    frame=prepare(m,seed)
    t=tokenizer(m,1)
    model=load(m,1,dev)
    begin=time.monotonic()
    with (folder/(m+'.control.txt')).open('x') as f:
        def call(step,ids,owners,cfg):
            x=ids[::-1] if reverse else ids
            y=[]
            for sl in slabs(len(x),cfg['batch']):
                y.extend(greedy(model,t,cfg,x[sl],dev))
            if reverse:y.reverse()
            print(encode(dict(step=step,owners=owners,ids=ids,y=y)),file=f,flush=True)
            print('wave',step,'calls',len(ids),'elapsed',round(time.monotonic()-begin,2),flush=True)
            return y
        with torch.inference_mode():
            known=run(m,seed,t,frame,call)
        print(encode(dict(complete=True,triples=len(known))),file=f,flush=True)

if __name__=='__main__':
    op,m,s,*extra=sys.argv[1:]
    if op in ('export','verify'):export(m,int(s),op=='verify')
    else:
        assert op=='worker'
        collect(m,int(s),Path(extra[0]),len(extra)>1)
