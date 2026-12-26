"""Can the model use what it has just reported? All insertions are model winners or fixed text."""
import json,sys,time
from pathlib import Path
import torch
import numpy as np
from fork_run import apply
from branches import build,pack
from model import load,tokenizer

VARIANTS=('table','arithmetic','equation','trace','repeat','repeat_key')
def pieces(row,style):
    key=row['probes']['number']['suffix'].split('line.\n')[1].split('\nThe number')[0]
    read=row['probes']['read']['suffix']
    if style=='table':
        return ('\n\nTable:\n'+key+read,' = ',' + 1 = ')
    if style=='arithmetic':
        return ('\n\n'+key+read,' = ','\nAdding 1 gives ')
    if style=='equation':
        return ('\n\n'+key+read,' = ','\nWhat is @ + 1?\n@ + 1 = ')
    if style=='trace':
        return ('\n\nCodebook:\n'+key+read,'.\nThe code for @ is ','\n@ + 1 = ')
    if style=='repeat':
        return (read,'.\n\nLook up the number:\n'+key+'\n@ = ','\n@ + 1 = ')
    if style=='repeat_key':
        return (read,'.\n\n'+key+'\nWhat is the number for @?\n@ = ','\n@ + 1 = ')
    raise ValueError(style)

def pieces_ids(t,rows,style):
    scripts=[]
    for r in rows:
        first,*later=pieces(r,style)
        prefix=t.encode(r['text']+first)
        assert prefix[:r['n']]==t.encode(r['text'])
        assert '@' not in first
        # A field @ is replaced by exactly the token chosen at the preceding blank.
        def parse(x):
            result=[]
            for i,chunk in enumerate(x.split('@')):
                if i:result.append(-1)
                # Winner already contains its leading space on the role task, not on digits.
                result.extend(t.encode(chunk,add_special_tokens=False))
            return result
        script=[prefix,parse(later[0].replace(' @','@')),parse(later[1])]
        scripts.append(script)
    for a,b in zip(scripts[::2],scripts[1::2],strict=True):
        assert a[1:]==b[1:]
        assert sum(x!=y for x,y in zip(a[0],b[0],strict=True))==1
    return scripts

def materialize(scripts,winners,t,dev,width):
    xs=[s[0].copy() for s in scripts]
    for k,v in enumerate(winners):
        for i,x in enumerate(xs):
            x.append(v[i])
            x.extend(v[i] if tok==-1 else tok for tok in scripts[i][k+1])
    assert max(map(len,xs))<=width<=128
    return dict(input_ids=torch.tensor([x+[t.pad_token_id]*(width-len(x)) for x in xs],device=dev),
        attention_mask=torch.tensor([[1]*len(x)+[0]*(width-len(x)) for x in xs],device=dev))

def answer(model,m,t,rows,scripts,arm,ref,swap,width):
    guesses=[]
    diffs=[]
    for _ in range(3):
        batch=materialize(scripts,guesses,t,ref.device,width)
        z,h=apply(model,m,batch,rows,arm,swap=swap)
        diffs.append((h.float()-ref.float()).abs().amax(1).tolist())
        guesses.append(z.argmax(1).tolist())
    return dict(winner=guesses,change=diffs)

def ok(rows,outputs):
    targets=np.array([[r['probes'][p]['target'] for r in rows] for p in ('read','number','add')])
    assert len(outputs)==2 and len(rows)%2==0 and len(rows)>0
    winners=np.asarray([out['winner'] for out in outputs])
    assert winners.shape==(2,3,len(rows)) and np.issubdtype(winners.dtype,np.integer)
    assert winners.min()>=0
    return np.stack([x==targets[:,np.arange(len(rows))^i] for i,x in enumerate(winners)])

def merit(rows,outputs):
    correct=ok(rows,outputs)
    joint=correct.all((0,1))
    byrole=correct.reshape(2,3,-1,2).mean(2)
    return (min(joint[::2].mean(),joint[1::2].mean()),joint.mean(),byrole.min(),byrole.mean())

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    t=tokenizer(m,1)
    rows=build(m,t,spec['indices'])
    free=pack(t,rows,dev)['free']
    scripts={s:pieces_ids(t,rows,s) for s in VARIANTS}
    width=max(max(sum(map(len,x))+2 for x in group) for group in scripts.values())
    assert width<=128
    start=time.monotonic()
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,1,dev)
    with (dest/(m+'.serial.txt')).open('x') as f:
        def emit(o):print(json.dumps(o,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,rows=rows,spec=spec,width=width))
        for j,arm in enumerate([None]+spec['arms']):
            free_z,ref=apply(model,m,free,rows,arm)
            cases={}
            for style in (VARIANTS if arm is None else [best]):
                cases[style]=[answer(model,m,t,rows,scripts[style],arm,ref,s,width)
                              for s in (False,True)]
            if arm is None:
                best=max(VARIANTS,key=lambda s:merit(rows,cases[s]))
                for s in cases:print(s,merit(rows,cases[s]))
            emit(dict(arm=arm,style=best,first=free_z.argmax(1).tolist(),cases=cases))
            print(j,best,merit(rows,cases[best]),round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        torch.set_num_threads(2)
        spec=dict(indices=[0,2],arms=[dict(rule=['phase','early','branch',.22],
                    seed=17,withdraw=4,control='lag_8')])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,json.loads(Path(sys.argv[3]).read_text())[m],Path(sys.argv[2]))
