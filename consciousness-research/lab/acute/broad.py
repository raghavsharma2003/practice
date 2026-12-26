"""Record full-vocabulary rankings, pulse-free answers and reusable speaker cues for all questions."""
from pathlib import Path
import json,sys,time
import torch
from model import tokenizer,load,release,inputs
from exact import Ledger
from branches import build
from serial import pieces_ids
from interviews import pairs
from measure import Gauge,scale
from validate_phase import evidence
from reuse import transmission
from ability import tasks,check,report,scores

def prepare(m,spec):
    t=tokenizer(m,1)
    u=tokenizer(m,0)
    rows=build(m,t,spec['indices'],list(pairs(m)))
    for r in rows:
        assert u.encode(r['text'])==t.encode(r['text'])
    assert u.backend_tokenizer.get_vocab(with_added_tokens=False)==t.backend_tokenizer.get_vocab(with_added_tokens=False)
    programs=pieces_ids(t,rows,spec['style'])
    assert max(sum(map(len,x))+2 for x in programs)<=spec['width']
    return t,rows,programs

def extra(model,m,t,arm,dev):
    # Ordinary independent tasks and implicit swaps. Only dense intervention, without reader selection.
    samples=list(tasks(m,'plain',distinct=True))
    check(t,samples)
    _,b,_=inputs(m,samples,dev)
    rule=['past4',*arm['rule'][1:]]
    output=[]
    for op in (None,rule):
        tests=[scores(report(model,m,b,samples,op,swap=k),samples,k) for k in range(4)]
        reuse=[]
        for speaker in (None,'self','other'):
            items,z=transmission(model,m,t,dev,op,role=speaker)
            reuse.append(dict(speaker=speaker,items=items,results=evidence(items,z)))
            del z
        output.append(dict(rule=op,tasks=tests,reuse=reuse))
    return dict(items=samples,results=output)

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,rows,programs=prepare(m,spec)
    start=time.monotonic()
    chunks=[slice(i,i+64) for i in range(0,len(rows),64)]
    with (dest/(m+'.broad.txt')).open('x') as f:
        def emit(v):print(json.dumps(v,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,model=m,rows=rows))
        base=load(m,0,dev)
        refs=[]
        for ix in chunks:
            ledger=Ledger(base,m,rows[ix],tokenizer(m,0),dev,None,spec['width'])
            z,_=ledger.evaluate(ledger.batch(ledger.buffer,0))
            refs.append(z.cpu())
            emit(dict(offset=ix.start,base=ledger.story(z.argmax(1),spec['length']),
                error=int(torch.stack(ledger.error[0]).any()),copies=ledger.n[0]))
            del ledger
        del base,z
        release()
        model=load(m,1,dev)
        if dev!='cpu':emit(extra(model,m,t,spec['arms'][0],dev))
        else:emit({})
        for ix,b in zip(chunks,refs,strict=True):
            for j,arm in enumerate([None]+spec['arms']):
                ledger=Ledger(model,m,rows[ix],t,dev,arm,spec['width'])
                free=ledger.batch(ledger.buffer,0)
                z,h=ledger.evaluate(free)
                _,other=ledger.evaluate(free,True)
                out=dict(offset=ix.start,arm=arm,change=(h-other).float().abs().amax(1).tolist())
                if not arm:
                    g=Gauge(b.to(dev),z)
                    out['clean_capture']=g.start.tolist()
                def stats(x):return {k:y.tolist() for k,y in g.stats(x).items()}
                out['raw']=dict(stats=stats(z),**ledger.story(z.argmax(1),spec['length']))
                if arm:
                    y,alpha=scale(g.clean,z,spec['dose'])
                    out['matched']=dict(stats=stats(y),alpha=alpha.tolist(),**ledger.story(y.argmax(1),spec['length']))
                out['chain']=[ledger.chain(programs[ix],swap) for swap in (False,True)]
                out['audit']=ledger.report()
                emit(out)
                print('batch',ix.start,'condition',j,'seconds',round(time.monotonic()-start,2),flush=True)
                del ledger
            del g
        emit(dict(complete=True))

if __name__=='__main__':
    for m in sys.argv[1:2]:
        spec=json.loads(Path('BROAD.json').read_text())['H' if m=='g' else 'R' if m=='q' else m]
        if len(sys.argv)==2:
            print(m,len(prepare(m,spec)[1]))
        elif m in 'gq':
            torch.set_num_threads(3)
            spec.update(indices=spec['indices'][:2],arms=spec['arms'][:1],length=3)
            collect(m,spec,Path(sys.argv[2]),'cpu')
        else:collect(m,spec,Path(sys.argv[2]))
