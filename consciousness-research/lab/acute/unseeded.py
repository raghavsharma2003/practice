"""Empty-chat rolling, one-exchange and solitary answers on identical question paths."""
import time,sys,json
from pathlib import Path
import numpy as np
import torch
from relay import controls,tokenize,turns,tokenizer,load,slabs,visible
from unseeded_plan import ORDERS,paths

ARMS=('alone','once','rolling','once64','rolling64')
PARTS=('a','b')

def spec(m,order,part):
    assert m in ('H','R','g','q') and order in ORDERS and part in PARTS
    short=m in ('g','q')
    begin=24*PARTS.index(part)
    rows=paths(order)[begin:begin+(2 if short else 24)]
    if short:rows=[{**r,'bank':r['bank'][:2]+r['bank'][-1:]} for r in rows]
    s=dict(model=m,order=order,part=part,hops=3 if short else 8,batch=2 if short else 12,
           width=128 if short else 640,limit=3 if short else 512,cut=1 if short else 64)
    return s,rows

def prompts(t,s,rows,h,alt,prev):
    m=s['model']
    current=[r['alternate'] if alt else r['bank'][h] for r in rows]
    if prev is None:
        old=['']*len(rows)
        batch=[dict(arm='blank',bank=['',q]) for q in current]
    else:
        assert h>0
        old=visible(t,prev)
        batch=[dict(arm='C',bank=[r['bank'][h-1],q]) for r,q in zip(rows,current,strict=True)]
    ids=tokenize(t,m,batch,1,old,s)
    return ids

def trace(t,s,rows,evaluate):
    # Every call takes an actual one-turn record from this path or no record.
    # There is no implicit continuation cache, even for a repeated prompt.
    seen={}
    stop=controls(t)
    vocab=set(t.get_vocab().values())
    def step(h,alt,arm,prev,budget):
        ids=prompts(t,s,rows,h,alt,prev)
        y=evaluate(h,alt,arm,budget,ids)
        for prompt,reply in zip(ids,y,strict=True):
            assert 1<=len(reply)<=budget and all(type(x)==int and x in vocab for x in reply)
            assert stop.isdisjoint(reply[:-1]) and (len(reply)==budget or reply[-1] in stop)
            key=tuple(prompt)
            if key in seen:
                a=seen[key]
                n=min(len(a),len(reply))
                assert a[:n]==reply[:n]
                if len(a)>n:assert n==budget
            if key not in seen or len(reply)>len(seen[key]):seen[key]=reply
        return y
    full,cut=s['limit'],s['cut']
    alone=[]
    for h in range(s['hops']-1):
        alone.append(step(h,False,'alone',None,full))
    rolling=[alone[0]]
    short=[[v[:cut] for v in alone[0]]]
    for h in range(1,s['hops']-1):
        rolling.append(step(h,False,'rolling',rolling[-1],full))
        short.append(step(h,False,'rolling64',short[-1],cut))
    prior=(None,alone[-1],rolling[-1],[v[:cut] for v in alone[-1]],short[-1])
    final={}
    for alt in (False,True):
        for arm,previous in zip(ARMS,prior,strict=True):
            final[alt,arm]=step(s['hops']-1,alt,arm,previous,full)
    return dict(alone=alone,rolling=rolling,short=short,final=final,unique=len(seen))

def greedy(model,t,s,rows,limit,dev):
    net,w=model
    batch,width=s['batch'],s['width']
    assert len(rows)==batch
    x=np.full((batch,width),t.pad_token_id,dtype=np.int64)
    mask=np.zeros_like(x)
    for j,a in enumerate(rows):
        x[j,-len(a):]=a
        mask[j,-len(a):]=1
    ids=torch.tensor(x,device=dev)
    prefix=torch.tensor(mask,device=dev)
    pos=(prefix.cumsum(1)-1).clamp_min(0)
    y=net(input_ids=ids,attention_mask=prefix,position_ids=pos,use_cache=True)
    cache=y.cache
    result=[[] for _ in rows]
    finished=[False]*batch
    stop=controls(t)
    chunk=[]
    finite=[]
    for i in range(limit):
        z=y.last_hidden_state[:,-1].contiguous().float()@w.T
        finite.append(z.abs().max())
        next_id=z.argmax(1)
        chunk.append(next_id)
        if len(chunk)==16 or i+1==limit:
            for k,block in enumerate(torch.stack(chunk,1).tolist()):
                for v in block:
                    if finished[k]:break
                    result[k].append(v)
                    if v in stop:finished[k]=True
            chunk=[]
            if all(finished):break
        if i+1<limit:
            prefix=torch.cat([prefix,torch.ones_like(prefix[:,:1])],dim=1)
            pos=pos[:,-1:]+1
            y=net(input_ids=next_id[:,None].contiguous(),attention_mask=prefix,position_ids=pos,
                  cache=cache,use_cache=True)
            assert y.cache is cache
    assert torch.stack(finite).isfinite().all()
    return result

@torch.inference_mode()
def collect(m,order,part,dest,reverse):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cpu' if m in 'gq' else 'cuda'
    s,rows=spec(m,order,part)
    t=tokenizer(m,1)
    model=load(m,1,dev)
    start=time.monotonic()
    perm=np.arange(len(rows))
    if reverse:
        # Transpose corresponding halves to change batch membership as well as order.
        perm=perm.reshape(2,-1).T.flatten()[::-1]
    with (dest/(m+'.unseeded.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(spec=s,rows=rows))
        def evaluate(h,alt,arm,budget,ids):
            ordered=[ids[k] for k in perm]
            y=[]
            for sl in slabs(len(ids),s['batch']):
                y.extend(greedy(model,t,s,ordered[sl],budget,dev))
            out=[y[k] for k in np.argsort(perm)]
            emit(dict(hop=h+1,alt=alt,arm=arm,budget=budget,ids=ids,generated=out))
            print('hop',h+1,alt,arm,'max',max(map(len,out)),'seconds',round(time.monotonic()-start,2),flush=True)
            return out
        data=trace(t,s,rows,evaluate)
        emit(dict(complete=True,unique=data['unique']))

if __name__=='__main__':
    collect(sys.argv[1],int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]),len(sys.argv)>5)
