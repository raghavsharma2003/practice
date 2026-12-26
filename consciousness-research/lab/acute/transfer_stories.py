"""One fixed pulse, row-matched controls and independent base continuations."""
import json,sys
from pathlib import Path
import torch
from branches import build
from exact import Ledger
from interviews import pairs
from model import load,tokenizer,release
from physical import prepare,blocks
from rowdose import collect
from prepare_transfer import SEEDS

def settings(m,rule,half):
    assert rule[0] in ('past4','past6','past8','past10','past12','past13') and half in (0,1)
    dev=json.loads(Path('BROAD.json').read_text())[m]
    arms=[]
    for group in ['lag_1','reverse_1','sign_1','local_1','circle_1','lag_8']:
        for seed in ([0] if group in ['lag_1','reverse_1'] else SEEDS):
            arms.append(dict(rule=['phase',*rule[1:]],withdraw=int(rule[0][4:]),window='both',direct=True,control=group,seed=seed))
    # Split at topic 24. Same row indices, digit codes and 48-row blocks as one uninterrupted run.
    return dict(bank='transfer',indices=list(range(768*half,768*(half+1),2)),
        calibration=[],arms=arms,style=dev['style'],length=40,width=128,
        steps=8,ceiling=.9,refine=10,cross=True,puzzle=True)

def lock(m):
    return json.loads(Path('TRANSFER.json').read_text())[m]['rule']

@torch.inference_mode()
def base(m,dest,dev='cuda'):
    t=tokenizer(m,0)
    u=tokenizer(m,1)
    r=list(pairs(m,bank='transfer' if dev=='cuda' else None))
    if dev=='cpu':r=r[:4]
    rows=build(m,t,list(range(0,len(r),2)),r)
    assert all(t.encode(x['text'])==u.encode(x['text']) for x in r)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,0,dev)
    with (dest/(m+'.ancestor.txt')).open('x') as f:
        def emit(d):print(json.dumps(d,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,rows=rows))
        for ix in blocks(rows):
            ledger=Ledger(model,m,rows[ix],t,dev,None,128)
            z,_=ledger.evaluate(ledger.batch(ledger.buffer,0))
            story=ledger.story(z.argmax(1),40 if dev=='cuda' else 3)
            assert ledger.n==[1,0] and not torch.stack(ledger.error[0]).any()
            emit(dict(offset=ix.start,story=story))
            del ledger
            print('base',ix.start,flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m,cmd=sys.argv[1:3]
    if cmd=='smoke':
        assert m in 'qg'
        dest=Path(sys.argv[3])
        torch.set_num_threads(3)
        base(m,dest,'cpu')
        release()
        spec=settings('H' if m=='g' else 'R',['past4','middle','apart',.22],0)
        spec.pop('bank')
        spec.update(calibration=[],indices=[8,12],steps=2,length=3,refine=3,
                    arms=[spec['arms'][j] for j in (0,1,2,5,8,11)])
        collect(m,spec,dest,'cpu')
    elif cmd=='base':base(m,Path(sys.argv[3]))
    else:
        spec=settings(m,lock(m),int(cmd))
        if len(sys.argv)==3:
            t,b,r,s=prepare(m,spec)
            print(m,cmd,len(b),len(r),max(sum(map(len,x))+2 for x in s))
        else:collect(m,spec,Path(sys.argv[3]))
