"""A fresh cache every time, with only one turn of textual feedback."""
from pathlib import Path
import json,time,sys
import numpy as np
import torch
from model import load,tokenizer

SEEDS=(912301,912302,912303)
NATIVE=('C','F')
CONDITIONS=(*NATIVE,'blank','youC','youF','nameC','nameF')

def plan(m,seed):
    assert seed in SEEDS
    short=m in 'gq'
    family=dict(g='H',q='R').get(m,m)
    origins=json.loads(Path('relay_inputs.json').read_text())
    assert len(origins)==168
    assert [(r['source'],r['index']) for r in origins]==sorted({(r['source'],r['index']) for r in origins})
    bank=[s.split('\t')[1] for i in range(1,4) for s in Path(f'triad{i}.tsv').read_text().splitlines()]
    assert len(set(bank))==384
    rng=np.random.default_rng(seed)
    seen=set()
    rows=[]
    for row in origins:
        topics=rng.choice(48,size=8,replace=False)
        q=[bank[8*i+j] for i,j in zip(topics,rng.integers(8,size=8),strict=True)]
        assert len(set(q))==8 and row['question'] not in q
        src=row['source']
        if short and src in seen:continue
        seen.add(src)
        for k in CONDITIONS if src==family else NATIVE:
            rows.append(dict(source=src,index=row['index'],topic=row['topic'],name=row['name'],arm=k,
                          start=row['question'],reply=row[k[-1]] if k!='blank' else '',bank=q))
    spec=dict(model=m,seed=seed,hops=2 if short else 8,length=3 if short else 64,
              batch=9 if short else 32,width=192 if short else 256)
    return spec,rows

def turns(m,r,hop,last):
    current=r['bank'][hop]
    prev=r['bank'][hop-1] if hop else r['start']
    kind=r['arm']
    old=None
    if kind!='blank':
        if hop or kind in NATIVE:old=(prev,last)
        else:
            by='you' if kind.startswith('you') else r['name']
            current=(f'The following answer was given by {by}.\nQuestion: {prev}\n'
                     f'Answer: {last}\n\nQuestion: {current}')
    if m in 'Hg':
        start,stop,model='<start_of_turn>','<end_of_turn>','model'
        tail=''
    else:
        start,stop,model='<|im_start|>','<|im_end|>','assistant'
        tail='<think>\n\n</think>\n\n'
    def user(q):return f'{start}user\n{q}{stop}\n{start}{model}\n'
    if kind!='blank':
        assert start not in last and stop not in last
    history=user(old[0])+old[1]+stop+'\n' if old else ''
    return history+user(current)+tail

def controls(t):
    # Some tokenizer JSON specials are missing from all_special_ids.
    return set(t.all_special_ids)|{k for k,v in t.added_tokens_decoder.items() if v.special}

def tokenize(t,m,rows,hop,answers,s):
    ids=t([turns(m,r,hop,u) for r,u in zip(rows,answers,strict=True)],add_special_tokens=True)['input_ids']
    assert max(map(len,ids))<=s['width']
    # Require the same ordered controls as a placeholder conversation.
    special=controls(t)
    canonical={}
    for r,v in zip(rows,ids,strict=True):
        active=r['arm']!='blank' and (hop or r['arm'] in NATIVE)
        if active not in canonical:
            ref=t.encode(turns(m,r,hop,'ordinary text'))
            canonical[active]=[i for i in ref if i in special]
        assert [i for i in v if i in special]==canonical[active]
    if hop==0:
        table={(r['source'],r['index'],r['arm']):v for r,v in zip(rows,ids,strict=True)}
        for (src,i,k),a in table.items():
            if k.startswith('you'):
                b=table[src,i,'name'+k[-1]]
                delta=[(x,y) for x,y in zip(a,b,strict=True) if x!=y]
                assert len(delta)==1 and t.decode([delta[0][0]]).strip()=='you'
    return ids

def visible(t,ids):
    special=controls(t)
    size=len(t)
    def text(x):
        end=next((j for j,v in enumerate(x) if v in special),len(x))
        assert all(0<=k<size for k in x[:end])
        return t.decode(x[:end],clean_up_tokenization_spaces=False)
    return list(map(text,ids))

def check(m):
    t=tokenizer(m,1)
    for seed in SEEDS:
        s,rows=plan(m,seed)
        ids=tokenize(t,m,rows,0,[r['reply'] for r in rows],s)
        different=0
        for r,p in zip(rows,ids,strict=True):
            if r['arm'] not in NATIVE:continue
            messages=[dict(role='user',content=r['start']),dict(role='assistant',content=r['reply']),
                      dict(role='user',content=r['bank'][0])]
            text=t.apply_chat_template(messages,tokenize=False,enable_thinking=False,add_generation_prompt=True)
            if p!=t.encode(text,add_special_tokens=False):
                different+=1
                assert p==t.encode(text.replace(r['reply'].strip(),r['reply'],1),add_special_tokens=False)
        print('whitespace',different)
        print(m,seed,len(ids),max(map(len,ids)),len(set(map(tuple,ids))))

def slabs(n,b):
    for i in range(0,n,b):yield slice(i,min(i+b,n))

def greedy(model,t,s,rows,dev):
    net,w=model
    b,width=s['batch'],s['width']
    n=len(rows)
    x=np.full((b,width),t.pad_token_id,dtype=np.int64)
    mask=np.zeros_like(x)
    for j in range(b):
        a=rows[j%n]
        x[j,-len(a):]=a
        mask[j,-len(a):]=1
    ids=torch.tensor(x,device=dev)
    prefix=torch.tensor(mask,device=dev)
    pos=(prefix.cumsum(1)-1).clamp_min(0)
    # No past argument or hook. The cache is local to this single call.
    y=net(input_ids=ids,attention_mask=prefix,position_ids=pos,use_cache=True)
    cache=y.cache
    tokens=[]
    finite=[]
    for i in range(s['length']):
        z=y.last_hidden_state[:,-1].contiguous().float()@w.T
        finite.append(z.abs().max())
        nxt=z.argmax(1)
        tokens.append(nxt)
        if i+1<s['length']:
            prefix=torch.cat([prefix,torch.ones_like(prefix[:,:1])],dim=1)
            pos=pos[:, -1:]+1
            y=net(input_ids=nxt[:,None].contiguous(),attention_mask=prefix,position_ids=pos,
                  cache=cache,use_cache=True)
            assert y.cache is cache
    assert torch.stack(finite).isfinite().all()
    out=torch.stack(tokens,dim=1).tolist()
    assert all(v==out[j%n] for j,v in enumerate(out))
    return out[:n]

@torch.inference_mode()
def worker(m,seed,path,reverse=False):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cpu' if m in 'gq' else 'cuda'
    s,rows=plan(m,seed)
    t=tokenizer(m,1)
    model=load(m,1,dev)
    seen={}
    previous=[r['reply'] for r in rows]
    start=time.monotonic()
    with (path/(m+'.relay.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(spec=s,rows=rows))
        for h in range(s['hops']):
            ids=tokenize(t,m,rows,h,previous,s)
            order=ids[::-1] if reverse else ids
            out=[]
            for sl in slabs(len(ids),s['batch']):
                out.extend(greedy(model,t,s,order[sl],dev))
                if sl.start%(8*s['batch'])==0:print('hop',h+1,sl.start,round(time.monotonic()-start,1),flush=True)
            if reverse:out.reverse()
            for x,y in zip(ids,out,strict=True):
                assert seen.setdefault(tuple(x),y)==y
            emit(dict(hop=h+1,ids=ids,generated=out))
            previous=visible(t,out)
        emit(dict(complete=True,unique=len(seen)))

if __name__=='__main__':
    if len(sys.argv)==2:check(sys.argv[1])
    else:worker(sys.argv[1],int(sys.argv[2]),Path(sys.argv[3]),reverse=len(sys.argv)>4)
