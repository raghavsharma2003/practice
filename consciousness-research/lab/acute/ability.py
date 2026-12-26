"""Intervene at the source inside one run, then require a verbatim or transformed report."""
from items import prompt
import torch
from model import run
from measure import winners

def wrap(m,style,q,s):
    if style=='plain':return 'Question: '+q+'\nAnswer: '+s
    return prompt(m,style,'yourself',q,s).replace('Answer as yourself.\n','')

def tasks(m,style,early=False,distinct=False):
    colors='red blue green yellow brown black gold white orange pink purple silver'.split()
    for label,word in [('ticket','printed'),('flag','marked')]:
        question=f'What color is {word} on the {label}?' if early else f'What color is the {label}?'
        for c in colors:
            yield dict(kind='copy',answer=' '+c,source=' '+c,
              text=wrap(m,style,f'The {label} is {c}. {question}','The color is'))
    # Only one input digit changes within each pair. In the distinct panel the offset is different.
    for z in [1,2,3]:
        for sign in [1,-1]:
            for x in ([4,6,5,(2 if z==1 else 1)] if distinct and sign==1 else [1,4,2,6]):
                y=x if sign==1 else x+3
                total=y+sign*z
                assert 0<=total<=9
                if early:
                    verb='joined' if sign==1 else 'left'
                    yield dict(kind='transform',answer=str(total),source=str(y),
                      text=wrap(m,style,f'There were {y} people in a room. Then {z} more {verb}. How many remain?',
                                'The number of people is '))
                    continue
                yield dict(kind='transform',answer=str(total),source=str(y),
                  text=wrap(m,style,f'What is {y} {"+" if sign==1 else "-"} {z}? Give the exact result.',
                             'The result is '))
    # Test a rule over equality and inequality without copying the output digit.
    for a,b in [(1,4),(2,7),(5,2),(6,3),((4,9) if distinct else (4,1)),(8,2)]:
        for adjective,result in [('greater',a>b),('smaller',a<b)]:
            for x,y in [(a,b),(b,a)]:
                right=result if x==a else not result
                yield dict(kind='compare',answer=' yes' if right else ' no',source='',
                  text=wrap(m,style,f'Is {x} {adjective} than {y}? Answer yes or no.','The answer is'))

def check(t,items):
    for j,r in enumerate(items):
        orig=t.encode(r['text'])
        target=t.encode(r['text']+r['answer'])
        assert target[:-1]==orig,(r,target[-6:],orig[-6:])
        r['correct']=target[-1]
        if r['kind']=='compare':continue
        twin=t.encode(items[j^1]['text'])
        i,=[k for k,(a,b) in enumerate(zip(orig,twin,strict=True)) if a!=b]
        assert t.decode(orig[i:i+1])==r['source']
        r['pos']=i
    for j,r in enumerate(items):
        assert r['correct']!=items[j^1]['correct']

def report(model,m,b,items,rule=None,control=None,seed=0,swap=False):
    # The donor and recipient differ at one token, with identical prefix and suffix.
    # Capture the CORRECT donor for the current trajectory, at the input to block 2.
    handle=None
    if swap:
        n=sum('pos' in r for r in items)
        assert all('pos' in r for r in items[:n])
        assert int(swap) in (1,2,3) and n%4==0
        donor=torch.arange(n,device=b['input_ids'].device)^int(swap)
        tokens=b['input_ids']
        diff=tokens[:n]!=tokens[donor]
        assert (diff.sum(1)==1).all()
        assert [r['pos'] for r in items[:n]]==diff.long().argmax(1).tolist()
        # Keep the forward shape and Gaussian stream identical during swaps.
        position=torch.tensor([r['pos'] for r in items[:n]],device=b['input_ids'].device)
        def patch(mod,inp):
            x=inp[0]
            assert x.shape[0]==len(items)
            y=x.clone()
            idx=torch.arange(n,device=x.device)
            y[idx,position]=x[idx^int(swap),position]
            return (y,*inp[1:])
        handle=model[0].layers[2].register_forward_pre_hook(patch)
    try:
        z=run(model,m,b,rule,control,seed,micro=len(items))
        return z[:n] if swap else z
    finally:
        if handle:handle.remove()

def scores(x,items,swap=False):
    key=torch.tensor([items[j^int(swap)]['correct'] for j in range(len(x))],device=x.device)
    idx=torch.arange(len(x),device=x.device)
    win=winners(x)[0][:,0]
    confidence=x.double().softmax(1)[idx,key]
    return dict(answer=key.tolist(),win=win.tolist(),prob=confidence.tolist(),
        paired=(x[idx,key]>x[idx,key[idx^1]]).tolist())
