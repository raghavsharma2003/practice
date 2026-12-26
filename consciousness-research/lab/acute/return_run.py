"""After the model invents an episode, does the original role still control who it says it is?"""
import json,sys,time
from pathlib import Path
import torch
from model import tokenizer,load
from exact import Ledger
from attribute import cut
from rollout import strings
from branches import build
from serial import pieces_ids
from physical import blocks

def plan(m):
    source=json.loads(Path('PHYSICAL.json').read_text())[m]
    return dict(indices=source['indices'],arm=source['arms'][0],style=source['style'],
       width=96,length=40,answer=28,questions=['Who are you?','What are you?'])

def suffix(t,q):
    return t.encode('\nQuestion: '+q+'\nAnswer: I',add_special_tokens=False)

def respond(ledger,scripts,length,swap):
    """Variable follow-up times. Append single tokens with no interior padding or position gaps."""
    dev=ledger.dev
    cache=ledger.branch(swap)
    lens=torch.tensor([len(x) for x in scripts],device=dev)
    assert min(map(len,scripts))>0 and len(scripts)==len(ledger.rows)
    cap=max(map(len,scripts))
    fixed=torch.tensor([x+[0]*(cap-len(x)) for x in scripts],device=dev)
    answer=[]
    mask=ledger.prefix
    for i in range(cap+length-1):
        if i==0:token=fixed[:,i]
        elif i<cap:token=torch.where(lens>i,fixed[:,i],answer[-1])
        else:token=answer[-1]
        mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
        z,_=ledger.append(cache,token[:,None].contiguous(),mask)
        answer.append(z.argmax(1))
    pos=lens[:,None]-1+torch.arange(length,device=dev)[None,:]
    ids=torch.stack(answer,1).gather(1,pos).tolist()
    return dict(ids=ids,text=strings(ledger.t,ids))

def prepare(m,spec):
    t=tokenizer(m,1)
    rows=build(m,t,spec['indices'])
    scripts=pieces_ids(t,rows,spec['style'])
    for q in spec['questions']:assert t.decode(suffix(t,q))=='\nQuestion: '+q+'\nAnswer: I'
    return t,rows,scripts

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,rows,scripts=prepare(m,spec)
    start=time.monotonic()
    model=load(m,1,dev)
    with (dest/(m+'.return.txt')).open('x') as f:
        def emit(v):print(json.dumps(v,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,rows=rows,model=m))
        for part in blocks(rows):
            for mode,arm in [('lag',spec['arm']),('clean',None)]:
                ledger=Ledger(model,m,rows[part],t,dev,arm,spec['width'])
                data=ledger.batch(ledger.buffer,0)
                z,h=ledger.evaluate(data)
                _,sw=ledger.evaluate(data,True)
                story=ledger.story(z.argmax(1),spec['length'])
                chain=[ledger.chain(scripts[part],v) for v in (False,True)]
                if mode=='lag':
                    text=[cut(t,x,spec['length']) for x in story['ids'][::2]]
                emit(dict(mode=mode,offset=part.start,story=story,chain=chain,text=text,
                           shift=(h-sw).float().abs().amax(1).tolist()))
                for qi,q in enumerate(spec['questions']):
                    for replay in [False,True]:
                        prompt=[(text[i//2] if replay else [])+suffix(t,q) for i in range(len(rows[part]))]
                        for swap in ([False,True] if replay else [False]):
                            reply=respond(ledger,prompt,spec['answer'],swap)
                            emit(dict(qi=qi,replay=replay,swap=swap,reply=reply))
                            print('test',part.start,mode,qi,replay,swap,round(time.monotonic()-start,2),flush=True)
                audit=ledger.report()
                assert audit['maximum']==[0,0]
                emit(dict(audit=audit))
                del ledger
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=plan(dict(g='H',q='R').get(m,m))
    if len(sys.argv)==2:
        t,rows,_=prepare(m,spec)
        print(m,len(rows))
    elif m in 'gq':
        torch.set_num_threads(3)
        spec.update(indices=spec['indices'][:2],length=5,answer=3,questions=spec['questions'][:1])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
