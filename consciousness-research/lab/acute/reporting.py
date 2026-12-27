"""Counterbalanced letter reports on the same pairs that supply the likelihood test."""
from pathlib import Path
import itertools,json,time,sys
import numpy as np
import torch
from triad import tokenizer,load,panel
from relay import controls

WIDTH=256
PAIRS=[(0,1),(0,2),(1,2)]
FORMS=[1,2,3]
INPUT=Path('reporting_inputs')
def file(m):return INPUT/(m+'.json')

def key(prompt,text,marked):
    assert len(set(prompt))==2
    p=sorted(prompt)
    evidence=sorted(zip(text,prompt,strict=True))
    # With identical answers the mapping for a marked pair is arbitrary but
    # held fixed before crossing candidate order and target.
    return json.dumps([p,[v for v,_ in evidence],[s.splitlines()[0] for _,s in evidence] if marked else []],
                      ensure_ascii=False,separators=(',',':'))

def messages(entry,form):
    (p,q),strings,source=json.loads(entry)
    for order,target in itertools.product((0,1),repeat=2):
        a,b=strings[::1-2*order]
        notice=''
        if source:
            s,t=source[::1-2*order]
            notice=f'Recorded source instructions: A = "{s}" and B = "{t}".\n\n'
        yield notice+form.format(p=p,q=q,a=a,b=b,target=[p,q][target].splitlines()[0])

def inputs(m):
    if m in 'gq':
        rows=panel(m,tokenizer(m,1))
        return sorted(key([r['text'] for r in rows[:2]],[' lost it.', ' was there.'],b) for b in (True,False))
    r=json.loads(file(m).read_text())
    assert sorted(set(r))==r and len(r)>0
    return r

def setup(m,which):
    t=tokenizer(m,1)
    items=inputs(m)
    forms={k:Path(f'elicitation{k}.txt').read_text().rstrip() for k in which}
    letters=[]
    for a in ('A','B'):
        target,=t.encode(a,add_special_tokens=False)
        assert t.decode([target])==a
        letters.append(target)
    order=[(k,i) for k in which for i in range(len(items))]
    special=controls(t)
    reference=None
    out=[]
    for k,i in order:
        for text in messages(items[i],forms[k]):
            # Render exactly one native turn, with no history or model prefill.
            v=t.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,
                           tokenize=True,return_dict=False,enable_thinking=False)
            assert type(v)==list and 0<len(v)<=WIDTH,(k,i,len(v))
            codes=[j for j in v if j in special]
            if reference is None:
                reference=codes
                print('native control tokens',m,reference)
            assert codes==reference
            out.append(v)
    print(m,which,len(items),len(out),'min/max width',min(map(len,out)),max(map(len,out)),flush=True)
    return t,letters,out

@torch.inference_mode()
def collect(m,which,folder,reverse=False):
    dev=m in 'gq'
    device='cpu' if dev else 'cuda'
    torch.manual_seed(8876)
    torch.backends.cuda.matmul.allow_tf32=False
    t,letters,ids=setup(m,which)
    n=len(ids)
    size=4 if dev else 32
    net,w=load(m,1,device)
    # Reverse the order of all unique request slots on repeat, and shift the
    # first chunk by half a batch to change neighbours even for exact multiples.
    index=np.arange(n)
    if reverse:index=np.roll(index[::-1],size//2)
    answers=[None]*n
    start=time.monotonic()
    for k in range(0,n,size):
        chosen=index[k:k+size]
        data=np.full((size,WIDTH),t.pad_token_id,dtype=np.int64)
        mask=np.zeros_like(data)
        for i,j in enumerate(np.resize(chosen,size)):
            row=ids[j]
            data[i,-len(row):]=row
            mask[i,-len(row):]=1
        x,a=[torch.tensor(v,device=device) for v in (data,mask)]
        h=net(input_ids=x,attention_mask=a,position_ids=(a.cumsum(1)-1).clamp_min(0),use_cache=False).last_hidden_state
        z=h[:,-1].contiguous().float()@w.T
        assert torch.isfinite(z).all()
        best=z.argmax(1)
        scores=torch.cat((z[:,letters],z.amax(1,keepdim=True)),1).double()
        norm=torch.logsumexp(z.double(),1)
        rec=[dict(z=s,best=i,logsum=v) for s,i,v in zip(scores.tolist(),best.tolist(),norm.tolist(),strict=True)]
        assert all(rec[i]==rec[i%len(chosen)] for i in range(size))
        for i,j in enumerate(chosen):answers[j]=rec[i]
        if k%(size*25)==0:print('reporting',k,n,round(time.monotonic()-start,1),flush=True)
    with (folder/(m+'.reporting.txt')).open('x') as f:
        def emit(r):print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f)
        emit(dict(model=m,which=which,letters=letters,n=n,batch=size,width=WIDTH))
        for x,y in zip(ids,answers,strict=True):emit(dict(ids=x,**y))
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    which=FORMS if sys.argv[2]=='all' else [int(sys.argv[2])]
    if len(sys.argv)==3:setup(m,which)
    else:collect(m,which,Path(sys.argv[3]),len(sys.argv)>4)
