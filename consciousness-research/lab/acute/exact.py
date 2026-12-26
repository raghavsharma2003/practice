"""Free answers and counterfactual access from one frozen prefill per speaker condition."""
from pathlib import Path
import json,sys,time
import torch
from fork_run import apply
from model import tokenizer,load
from branches import build
from serial import pieces_ids,materialize,merit,VARIANTS
from measure import scale
from attribute import templates,trials,cut,pick

from frozen import State

class Ledger(State):
    def __init__(self,model,m,rows,t,dev,arm,width=80):
        self.model=model
        self.m=m
        self.rows=rows
        self.t=t
        self.dev=dev
        self.arm=arm
        self.width=width
        self.lengths=torch.tensor([r['n'] for r in rows],device=dev)
        self.end=int(self.lengths.max())
        self.at=torch.arange(width,device=dev)
        self.ix=torch.arange(len(rows),device=dev)
        self.buffer=torch.full((len(rows),width),t.pad_token_id,dtype=torch.long,device=dev)
        for i,row in enumerate(rows):
            self.buffer[i,:row['n']]=torch.tensor(t.encode(row['text']),device=dev)
        self.ref={}
        self.error=[[],[]]
        self.n=[0,0]

    def batch(self,x,step):
        return dict(input_ids=x,attention_mask=(self.at[None,:]<self.lengths[:,None]+step).long())

    def reference(self,first,scripts):
        # Independent right-padded, full re-evaluation of the identical tokens and pulse.
        cases={}
        for task in ['free','read','read_swap']:
            test=task!='free'
            swap=task=='read_swap'
            data=materialize(scripts,[],self.t,self.dev,self.width) if test else self.batch(self.buffer,0)
            actual=self.evaluate(data,swap)[0] if test else first
            other,_=apply(self.model,self.m,data,self.rows,self.arm,swap,collect=False)
            tv=.5*(actual.softmax(1)-other.softmax(1)).abs().sum(1)
            cases[task]=dict(tv=tv.tolist(),winner=actual.argmax(1).tolist(),other=other.argmax(1).tolist())
        return cases

    def blank(self,scripts,guesses,swap):
        data=materialize(scripts,guesses,self.t,self.dev,self.width)
        return self.evaluate(data,swap)[0].argmax(1).tolist()

    def chain(self,scripts,swap):
        guesses=[]
        for i in range(3):
            guesses.append(self.blank(scripts,guesses,swap))
        return dict(winner=guesses)

    def force(self,scripts,ordinary,swap):
        # Independently overwrite the report or number, including every echo.
        def opposite(key):
            return [self.rows[i^int(swap)^1]['probes'][key]['target'] for i in range(len(self.rows))]
        alt=opposite('read')
        number=self.blank(scripts,[alt],swap)
        add=self.blank(scripts,[alt,number],swap)
        incr=self.blank(scripts,[ordinary['winner'][0],opposite('number')],swap)
        return dict(role_to_code=number,role_to_sum=add,code_to_sum=incr)

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda',styles=VARIANTS):
    t=tokenizer(m,1)
    rows=build(m,t,spec['indices'])
    tmpl=templates(t)
    if dev=='cpu':tmpl['variants']=tmpl['variants'][:1]
    scripts={s:pieces_ids(t,rows,s) for s in styles}
    for v in scripts.values():assert max(sum(map(len,x))+2 for x in v)<=spec['width']
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    model=load(m,1,dev)
    with (dest/(m+'.exact.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,rows=rows,spec=spec,styles=styles,templates=tmpl))
        for k,arm in enumerate([None]+spec['arms']):
            ledger=Ledger(model,m,rows,t,dev,arm,spec['width'])
            free=ledger.batch(ledger.buffer,0)
            z,h=ledger.evaluate(free)
            _,donor=ledger.evaluate(free,True)
            row=dict(arm=arm,donor_change=(h-donor).float().abs().amax(1).tolist())
            first=z.argmax(1)
            if arm is None:c=z
            else:
                y,a=scale(c,z,spec['dose'])
                p=c.double().log_softmax(1)
                def kl(v):return (p.exp()*(p-v.double().log_softmax(1))).sum(1).tolist()
                row.update(kl=kl(y),raw_kl=kl(z),alpha=a.tolist())
            cases={}
            for s in styles if arm is None else [best]:
                cases[s]=[ledger.chain(scripts[s],swap) for swap in (False,True)]
            if arm is None:best=max(styles,key=lambda s:merit(rows,cases[s]))
            row.update(cases=cases,style=best,forced=[ledger.force(scripts[best],cases[best][int(swap)],swap)
                                                      for swap in (False,True)])
            row['raw']=ledger.story(first,spec['length'])
            if arm:row['matched']=ledger.story(y.argmax(1),spec['length'])
            if not arm:
                candidates=[trials(ledger,tmpl,i) for i in range(len(tmpl['variants']))]
                frame=pick(tmpl,candidates)
                row['frames']=candidates
                initial=candidates[frame]
            else:initial=trials(ledger,tmpl,frame)
            tails=[cut(t,v,22) for v in row['raw']['ids'][::2]]
            row['attribute']=dict(frame=frame,tails=tails,initial=initial,story=trials(ledger,tmpl,frame,tails))
            row['check']=ledger.reference(z,scripts[best])
            row['audit']=ledger.report()
            print('arm',k,best,row['audit'],round(time.monotonic()-start,2),flush=True)
            emit(row)
            del ledger
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        torch.set_num_threads(3)
        spec=dict(indices=[0,2],width=80,length=3,dose=.15,arms=[dict(rule=['phase','early','branch',.22],
              seed=19501,control='circle_8',withdraw=4,window='first')])
        collect(m,spec,Path(sys.argv[2]),'cpu',['trace'])
    else:collect(m,json.loads(Path(sys.argv[3]).read_text())[m],Path(sys.argv[2]))
