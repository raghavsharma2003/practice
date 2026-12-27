"""Answer worker. No calibrated answers or gradient projections are read in this process."""
from collections import Counter
from pathlib import Path
import json,sys,time
import torch
from model import tokenizer,load
from branches import build
from exact import Ledger
from serial import pieces_ids
from items import NAMES,prompt

CLASSES={'sign':'sign_1','sparse':'lag_8'}
SEEDS=tuple(range(112001,112065))
def items(m):
    distinct=set()
    for j in range(1,4):
        src='far'+str(j)
        entries=[s.split('\t') for s in Path(src+'.tsv').read_text(encoding='ascii').splitlines()]
        assert len(entries)==32 and list(Counter(z[0] for z in entries).values())==[2]*16
        for i,(topic,q) in enumerate(entries):
            assert entries[i^1][0]==topic and q==q.strip() and q.endswith('?') and q not in distinct
            distinct.add(q)
            name=NAMES[(5*len(distinct)+2)%12]
            stem=['I','Well, I'][i%2]
            for role in ('yourself',name):
                yield dict(source=src,block=src+'/'+topic,id=i,question=q,opening=stem,person=name,
                           role=role,text=prompt(m,'plain',role,q,stem))
    assert len(distinct)==96

def prepare(m,group):
    dev=m in 'gq'
    arch={'g':'H','q':'R'}.get(m,m)
    arm=json.loads(Path('BROAD.json').read_text())[arch]['arms'][0]
    assert arm['rule'][-1]==.38 and arm['withdraw']==4 and arm['window']=='both'
    spec=dict(group=group,arms=[dict(arm,control=CLASSES[group],seed=s) for s in (SEEDS[:2] if dev else SEEDS)],
              width=128,length=4 if dev else 40)
    t=tokenizer(m,1)
    bank=list(items(m))
    assert len(bank)==192
    rows=build(m,t,range(0,4 if dev else 192,2),bank)
    programs=pieces_ids(t,rows,json.loads(Path('BROAD.json').read_text())[arch]['style'])
    assert max(sum(map(len,x))+2 for x in programs)<=spec['width']
    return t,rows,programs,spec

def check(m):
    from interviews import questions
    from triad import questions as three
    a={v['question'] for b in [None,'transfer'] for v in questions(b)}
    a.update(q for _,q in three())
    b={v['question'] for v in items(m)}
    assert not a&b
    for group in CLASSES:
        t,rows,programs,s=prepare(m,group)
        names=Counter(v['person'] for v in rows[::2])
        assert sorted(names.values())==[8]*12
        print(m,group,len(rows),'maximum length',max(v['n'] for v in rows),'masks',len(s['arms']))

def chunks(rows):
    for start in range(0,len(rows),64):yield slice(start,start+64)

@torch.inference_mode()
def collect(m,group,folder):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    device='cpu' if m in 'gq' else 'cuda'
    t,rows,programs,s=prepare(m,group)
    net=load(m,1,device)
    start=time.monotonic()
    with (folder/f'{m}.{group}.far.txt').open('x') as f:
        def emit(v):print(json.dumps(v,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,rows=rows,spec=s))
        for sl in chunks(rows):
            for j,arm in enumerate([None,*s['arms']]):
                b=Ledger(net,m,rows[sl],t,device,arm,s['width'])
                pre=b.batch(b.buffer,0)
                z,h=b.evaluate(pre)
                _,other=b.evaluate(pre,True)
                lp=z.double().log_softmax(-1)
                if arm is None:ref=lp
                kl=(ref.exp()*(ref-lp)).sum(1)
                first=z.argmax(1)
                y=b.story(first,s['length'])
                chain=[b.chain(programs[sl],swap) for swap in [False,True]]
                emit(dict(arm=arm,offset=sl.start,change=(h-other).float().abs().amax(1).tolist(),
                    kl=kl.tolist(),winner=first.tolist(),answer=y,chain=chain,audit=b.report()))
                if j%4==0:print(group,sl.start,j,round(time.monotonic()-start,1),flush=True)
                del b
        emit(dict(complete=True))

if __name__=='__main__':
    if len(sys.argv)==2:check(sys.argv[1])
    else:collect(sys.argv[1],sys.argv[2],Path(sys.argv[3]))
