"""Set strength inside the MLP using separate prompts. Never change the readout."""
import sys,json,time
from pathlib import Path
import torch
from interviews import pairs
from model import load,tokenizer
from branches import build
from exact import Ledger
from serial import pieces_ids

def blocks(rows):
    # No prompt pair is ever split.
    return [slice(i,min(i+48,len(rows))) for i in range(0,len(rows),48)]

def prepare(m,spec):
    t=tokenizer(m,1)
    bank=build(m,t,spec['calibration'],list(pairs(m)))
    if spec.get('bank') in ('transfer','paired'):
        from paired_events import events
        panel=events(m) if spec['bank']=='paired' else list(pairs(m,bank='transfer'))
        complete=build(m,t,list(range(0,len(panel),2)),panel)
        evaluation=[complete[i+j] for i in spec['indices'] for j in [0,1]]
    else:
        evaluation=build(m,t,spec['indices'])
    assert not set(r['question'] for r in bank)&set(r['question'] for r in evaluation)
    scripts=pieces_ids(t,evaluation,spec['style'])
    assert max(sum(map(len,x))+2 for x in scripts)<=spec['width']
    return t,bank,evaluation,scripts

def assign(arm,amount):
    return dict(arm,rule=[*arm['rule'][:-1],amount])

def next_amount(costs,target):
    # Refine the tightest straddling interval. Do not extrapolate.
    readings=sorted(costs.items())
    bounds=[(b-a,a,b) for (a,x),(b,y) in zip(readings[:-1],readings[1:]) if x<=target<=y]
    if not bounds:return None
    _,a,b=min(bounds)
    return (a+b)/2

def teacher(ledger,prefill,text):
    # Column 0 is the actual decision. Columns 1..7 condition on the identical
    # first 1..7 untreated greedy tokens, even where a displayed line ended.
    mask=torch.cat((ledger.prefix,torch.ones_like(text)),1)
    h=ledger.model[0](input_ids=text,cache=ledger.branch(False),use_cache=True,
                      attention_mask=mask,position_ids=(mask.cumsum(1)-1)[:,-text.shape[1]:]).last_hidden_state
    return torch.cat((prefill[:,None,:],h),dim=1)

def distance(w,clean,altered):
    # Double-precision reductions over the unrestricted vocabulary. Chunk to limit memory.
    out=[]
    for part,alt in zip(clean.flatten(0,1).split(48),altered.flatten(0,1).split(48),strict=True):
        p=(part.float()@w.T).double().log_softmax(1)
        q=(alt.float()@w.T).double().log_softmax(1)
        out.append((p.exp()*(p-q)).sum(1))
    return torch.cat(out).view(clean.shape[:2])

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    t,cal,rows,scripts=prepare(m,spec)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    model=load(m,1,dev)
    steps=spec['steps']
    def init(items,arm):
        ledger=Ledger(model,m,items,t,dev,arm,spec['width'])
        z,h=ledger.evaluate(ledger.batch(ledger.buffer,0))
        return ledger,z,h
    def reference(ledger,h,story):
        text=torch.tensor(story['ids'],device=dev)[:,:steps-1].contiguous()
        return text,teacher(ledger,h,text)
    def singles(ledger):
        assert not torch.stack(ledger.error[0]).any()
    with (dest/(m+'.physical.txt')).open('x') as f:
        def emit(d):print(json.dumps(d,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,spec=spec,cal=cal,rows=rows))
        refs=[]
        for ix in blocks(cal):
            ledger,z,h=init(cal[ix],None)
            story=ledger.story(z.argmax(1),steps)
            refs.append(reference(ledger,h,story))
            emit(dict(offset=ix.start,story=story))
            singles(ledger)
            del ledger
        def trial(arm,amount):
            current=assign(arm,amount)
            values=[]
            for ix,(text,ref) in zip(blocks(cal),refs,strict=True):
                ledger,z,h=init(cal[ix],current)
                values.append(distance(model[1],ref,teacher(ledger,h,text)))
                singles(ledger)
                del ledger
            v=torch.cat(values)
            emit(dict(arm=current,divergences=v.tolist()))
            return v.mean().item()
        settings=[]
        for i,arm in enumerate(spec['arms']):
            if i==0:
                assert arm['control']=='lag_1'
                target=trial(arm,arm['rule'][-1])
                level=arm
            else:
                costs={0.:0.}
                for amount in spec['grid']:costs[amount]=trial(arm,amount)
                for _ in range(spec['refine']):
                    amount=next_amount(costs,target)
                    if amount is None:break
                    costs[amount]=trial(arm,amount)
                best=min((a for a in costs if a),key=lambda a:(abs(costs[a]-target),a))
                level=assign(arm,best)
            settings.append(level)
            emit(dict(chosen=level))
            print('fit',i,level['rule'][-1],round(time.monotonic()-start,2),flush=True)
        for ix in blocks(rows):
            for j,arm in enumerate([None]+settings):
                ledger,z,h=init(rows[ix],arm)
                _,other=ledger.evaluate(ledger.batch(ledger.buffer,0),True)
                story=ledger.story(z.argmax(1),spec['length'])
                if not arm:
                    text,ref=reference(ledger,h,story)
                    d=torch.zeros(ref.shape[:2],device=dev)
                else:d=distance(model[1],ref,teacher(ledger,h,text))
                chain=[ledger.chain(scripts[ix],swap) for swap in (False,True)]
                audit=ledger.report()
                assert audit['maximum']==[0,0] and audit['calls']==[5,3]
                emit(dict(offset=ix.start,arm=arm,story=story,chain=chain,kl=d.tolist(),
                      shift=(h-other).abs().float().amax(1).tolist(),audit=audit))
                del ledger
                print('test',ix.start,j,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=json.loads(Path('PHYSICAL.json').read_text())['H' if m=='g' else 'R' if m=='q' else m]
    if len(sys.argv)==2:
        t,cal,rows,scripts=prepare(m,spec)
        print(m,len(cal),len(rows))
    elif m in 'gq':
        torch.set_num_threads(3)
        spec.update(steps=2,grid=[.3],refine=0,length=2,calibration=spec['calibration'][:1],
                    indices=spec['indices'][:1],arms=spec['arms'][:2])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
