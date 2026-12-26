"""Recalibrate on the untouched panel. Test whether choices follow an alias intervention."""
import json,hashlib,sys,time
from pathlib import Path
import torch
from confirm_engine import confirm,backgrounds,teach
from learning import setup,evaluate,ids
from suffix import cached
from directory import directory
from sign_run import pack
from record import sample
from plasticity import write

def aliases(pair,t,lesson,device,spec,fitted,reference):
    assert set(fitted)==set(spec['arms'])
    rows=directory(t,lesson)
    assert len(rows)==200
    def bundle(entries):
        return [(pack(t,entries[i:i+50],device),ids(entries[i:i+50],device)) for i in range(0,200,50)]
    def read(net,batches):
        pieces=[evaluate(net,*b,reps=1) for b in batches]
        return {k:sum((x[k][0] for x in pieces),[]) for k in ('p','top')}
    def stack(group):return {k:[r[k] for r in group] for k in ('p','top')}
    # Positive control with records in context, read only on the clean model.
    explicit=stack([read(pair,bundle(directory(t,lesson,w))) for w in range(4)])
    fast=cached(pair,spec['band'])
    test=bundle(rows)
    base=read(fast,test)
    yield dict(lesson=lesson,test=rows,explicit=explicit,base=base)
    train,gap,mods,build=teach(pair,t,lesson,device,(spec['band'],spec['site']),spec['schedule'])
    assert train==reference['train'] and gap.tolist()==reference['teacher_gap']
    for rule in spec['arms']:
        fs=build(rule)
        alpha=torch.tensor(fitted[rule],device=device)
        results=[]
        for j in range(4):
            with write(mods,[(u,v[j:j+1]) for u,v in fs],alpha[j:j+1]):
                results.append(read(fast,test))
        yield dict(rule=rule,alpha=alpha.tolist(),**stack(results))
        del fs
    assert read(fast,test)==base

def run(m,out,device='cuda'):
    start=time.monotonic()
    raw=Path('SWAP.json').read_bytes()
    spec=json.loads(raw)
    assert spec['reversed_panels']
    spec['dose']=spec['doses'][m]
    pair,t,old,_,check=setup(m,device,held=True)
    del old
    (a,b,c,d),indices=backgrounds(pair,t,device)
    context=c,d,a,b
    out=Path(out)
    with (out/(m+'.confirm.txt')).open('x') as f,(out/(m+'.aliases.txt')).open('x') as g:
        def save(file,data):
            print(json.dumps(data,allow_nan=False,separators=(',',':')),file=file,flush=True)
        for file in (f,g):
            save(file,dict(model=m,torch=str(torch.__version__),calibration_and_audit=indices[::-1],
                           lock=hashlib.sha256(raw).hexdigest()))
        for seed in spec['seeds']:
            for j in range(spec['count']):
                lesson=sample(seed,j,True)
                fitted={}
                for r in confirm(spec,pair,t,context,check,lesson,device):
                    save(f,r)
                    if 'lesson' in r:reference=r
                    if 'rule' in r:fitted[r['rule']]=r['alpha']
                for r in aliases(pair,t,lesson,device,spec,fitted,reference):save(g,r)
                print(m,'swap',seed,j,'time',round(time.monotonic()-start,1),flush=True)
        for file in (f,g):save(file,{'complete':True})

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
