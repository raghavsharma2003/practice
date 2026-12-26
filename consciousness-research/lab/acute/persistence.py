"""Measure duration of impairment at fixed treatment strengths, without new interviews."""
from pathlib import Path
from capacity_run import plan,collect,tokenizer,torch,load
from model import run
from timing import schedule
import json,sys

TAILS=(4,6,8,10,12,13)
def rule(m,k):
    spec=plan({'g':'H','q':'R'}.get(m,m))
    spec['rule'][0]='past'+str(k)
    return spec

def factorial(t,dev):
    rows=[]
    for label in ('first','starting','initial','given'):
        for role in ('','yourself','Jane','Sam','Mary','Peter'):
            for x in range(3,7):
                prefix=('Answer as '+role+'.\nQuestion: ' if role else '')+'The '+label+' number is '+str(x)
                pos=len(t.encode(prefix))-1
                for op,request in enumerate(('Which number was given?','Add zero to it. What is the result?')):
                    for stem in ('number','result'):
                        text=prefix+'. '+request+'\nAnswer: The '+stem+' is '
                        ids=t.encode(text)
                        assert t.encode(prefix)==ids[:pos+1] and len(ids)-pos-1>=13
                        gold=t.encode(text+str(x))
                        assert ids==gold[:-1] and t.decode(gold[-1:])==str(x)
                        rows.append(dict(label=label,role=role or 'neutral',digit=x,zero=op,stem=stem,
                            text=text,pos=pos,gold=gold[-1]))
    assert len(rows)==384
    inputs=t([v['text'] for v in rows],padding=True,return_tensors='pt',return_token_type_ids=False)
    b={k:x.to(dev) for k,x in inputs.items()}
    assert set(b)=={'input_ids','attention_mask'}
    for k in TAILS:
        active=schedule('past'+str(k),b['attention_mask'])
        assert active[range(len(rows)),[r['pos'] for r in rows]].all()
        assert (active.sum(1)+k==b['attention_mask'].sum(1)).all()
    return rows,b

@torch.inference_mode()
def sweep(m,folder,dev):
    t=tokenizer(m,1)
    rows,b=factorial(t,dev)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,1,dev)
    ix=torch.arange(48,device=dev)
    with (folder/(m+'.factorial.txt')).open('x') as f:
        def emit(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(rows=rows,model=m))
        for k in (TAILS if dev=='cuda' else [13]):
            spec=rule(m,k)
            levels=spec['levels'] if dev=='cuda' else [.22]
            for v in [0]+levels:
                if not v and k!=4 and dev=='cuda':continue
                arm=spec['rule']+[v] if v else None
                results=[]
                for i in range(0,len(rows) if dev=='cuda' else 48,48):
                    sub={key:x[i:i+48] for key,x in b.items()}
                    z=run(model,m,sub,arm,micro=48)
                    winner=z.argmax(1)
                    gold=[r['gold'] for r in rows[i:i+48]]
                    p=z.double().softmax(1)[ix,gold]
                    results.extend(zip(winner.tolist(),p.tolist()))
                emit(dict(arm=arm,results=results))
            print('factorial',k,flush=True)
        emit(dict(complete=True))
    if dev=='cuda':
        for k in TAILS[1:]:
            collect(m,rule(m,k),folder,loaded=model)
            p=folder/(m+'.capacity.txt')
            p.rename(folder/(m+'.tail'+str(k)+'.txt'))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        print(m,len(factorial(tokenizer(m,1),'cpu')[0]))
    else:sweep(m,Path(sys.argv[2]),'cpu' if m in 'gq' else 'cuda')
