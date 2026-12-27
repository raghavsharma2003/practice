"""Does the direction of change in text match across two separate receivers?"""
import csv,gzip,json,sys,random
from collections import Counter
from fractions import Fraction
from pathlib import Path
import numpy as np
from relay import SEEDS,plan,tokenizer,visible
from topic_counts import counts
from analyze import bootstrap,write
from ratio_bounds import bounds

def grams(s):
    return Counter(s[i:i+4] for i in range(len(s)-3))

def direction(c,f):
    # Positive rescaling of freq(f) - freq(c). Zero vector for a short string.
    a,b=grams(c),grams(f)
    na,nb=max(1,len(c)-3),max(1,len(f)-3)
    return {g:b[g]*na-a[g]*nb for g in a.keys()|b.keys() if b[g]*na!=a[g]*nb}

def sign(x,y):
    score=sum(a*y.get(k,0) for k,a in x.items())
    return (score>0)-(score<0)

def texts(root,m,t,seed):
    s,rows=plan(m,seed)
    ids=[i for i,r in enumerate(rows) if r['arm'] in ('C','F')]
    assert len(ids)==2*168
    with gzip.open(root/f'{m}.{seed}.relay.txt.gz','rt') as f:
        assert json.loads(next(f))==dict(spec=s,rows=rows)
        out=[]
        for j in range(8):
            record=json.loads(next(f))
            assert record['hop']==j+1 and len(record['generated'])==len(rows)
            out.append(visible(t,[record['generated'][i] for i in ids]))
        assert json.loads(next(f))['complete'] and not f.read()
    result={}
    for i,j in enumerate(ids[::2]):
        r=rows[j]
        assert r['arm']=='C' and rows[j+1]['arm']=='F' and ids[2*i+1]==j+1
        assert {**r,'arm':'F','reply':rows[j+1]['reply']}==rows[j+1]
        key=r['source'],r['index'],r['topic']
        result[key]=[(q,a[2*i],a[2*i+1]) for q,a in zip(r['bank'],out,strict=True)]
    assert len(result)==168
    return result

def characterize(y,den,w,topics):
    # Entries -1/0/+1, so (E[y]+1)/2 is assignment accuracy.
    n=y.size
    assert len(topics)==y.shape[1]
    weights=np.bincount(topics,weights=y.sum(0),minlength=48)
    good=den>0
    s=w@weights
    lo,hi,adj=bounds((s+den)[good],2*den[good],320)
    acc=(n+int(y.sum()))/(2*n)
    passed=(5*int(y.sum())>=n and adj>.5 and good.all() and (y.sum(1)>0).all())
    return dict(n=n,wins=int((y>0).sum()),ties=int((y==0).sum()),accuracy=acc,
                lo=lo,hi=hi,adjusted=adj,empty=int((~good).sum()),passed=bool(passed))

VIEWS={'full':slice(None),'first':slice(32),'rest':slice(32,None)}
PANELS={'all':SEEDS,'held':SEEDS[1:]}
def calculate(records,w):
    keys=list(records['H',SEEDS[0]])
    assert all(list(d)==keys for d in records.values())
    for view,sl in VIEWS.items():
        d={(m,s,k,h):direction(c[sl],f[sl])
           for (m,s),batch in records.items() for k,rows in batch.items()
           for h,(q,c,f) in enumerate(rows)}
        for source in 'HR':
            members=[k for k in keys if k[0]==source]
            assert len(members)==(79 if source=='H' else 89)
            topics=[k[-1] for k in members]
            for panel,seeds in PANELS.items():
                den=len(seeds)*(w@np.bincount(topics,minlength=48))
                for pairing,offset in [('same',0),('rotated',1)]:
                    pairs=list(zip(seeds,seeds[offset:]+seeds[:offset],strict=True))
                    for h in range(8):
                        same=sum(records['H',a][k][h][0]==records['R',b][k][h][0]
                                 for a,b in pairs for k in members)
                        y=np.array([[sign(d['H',a,k,h],d['R',b,k,h]) for k in members]
                                    for a,b in pairs],dtype=int)
                        assert offset or same==y.size
                        row=characterize(y,den,w,topics)
                        if h!=7 or view!='full':row['passed']=None
                        rates={f's{s}':None for s in SEEDS}
                        for s,v in zip(seeds,y,strict=True):rates[f's{s}']=(1+v.mean())/2
                        yield dict(source=source,panel=panel,pairing=pairing,view=view,hop=h+1,
                                   same_question=same,**rates,**row)

def test():
    # Compare against direct rational assignment costs; exchange either or both labels.
    def similarity(a,b):
        x,y=grams(a),grams(b)
        return Fraction(sum(v*y[g] for g,v in x.items()),max(1,x.total())*max(1,y.total()))
    r=random.Random(237961)
    for j in range(500):
        a,b,c,d=[''.join(r.choices('ªB\n ü',k=r.randrange(90))) for _ in range(4)]
        v=similarity(a,c)+similarity(b,d)-similarity(a,d)-similarity(b,c)
        p=sign(direction(a,b),direction(c,d))
        assert (v>0)-(v<0)==p
        assert sign(direction(b,a),direction(c,d))==-p
        assert sign(direction(b,a),direction(d,c))==p
        assert sign(direction(a,a),direction(c,d))==0
    w=np.ones((1000,48),dtype=int)
    y=np.array([[1,1,1,-1,-1]]*3)
    den=np.full(len(w),y.size)
    assert characterize(y,den,w,[0]*5)['passed']
    y[0,0]=0
    assert not characterize(y,den,w,[0]*5)['passed']
    keys=[(m,i,i%48) for m,n in [('H',79),('R',89)] for i in range(n)]
    records={(m,s):{k:[(str(s),'AAAA' if i<7 else 'same','BBBB' if i<7 else 'same')
                         for i in range(8)] for k in keys} for s in SEEDS for m in 'HR'}
    rows=list(calculate(records,w))
    assert len(rows)==192 and [x['passed'] for x in rows if x['passed'] is not None]==[False]*8
    for x in rows:
        assert x['same_question']==(x['n'] if x['pairing']=='same' else 0)
        assert x['ties']==(x['n'] if x['view']=='rest' or x['hop']==8 else 0)
        assert x['accuracy']==(.5 if x['ties'] else 1)
    print('PASS exact assignment, branch swap, tied continuations and inclusive threshold')

def compare(other):
    def table(p):
        with Path(p).open() as f:
            rows=list(csv.DictReader(f))
        t={tuple(r[k] for k in ('source','panel','pairing','view','hop')):r for r in rows}
        assert len(t)==len(rows)==192
        return t
    a,b=table('outputs/branch_match.csv'),table(other)
    assert a.keys()==b.keys()
    for k,row in a.items():
        for name in ('wins','ties','same_question','n','passed'):
            assert row[name]==b[k][name],(k,name,row[name],b[k][name])
        for name in ('accuracy','adjusted'):
            assert abs(float(row[name])-float(b[k][name]))<1.e-12,(k,name)
    print('PASS matched both panels, schedules, outcomes and lower bounds for all views and hops')

def main(root,dest):
    records={}
    for m in 'HR':
        t=tokenizer(m,1)
        for s in SEEDS:records[m,s]=texts(root,m,t,s)
    rows=list(calculate(records,counts(bootstrap('transfer'))))
    write(rows,dest)
    primary=[v for v in rows if v['passed'] is not None]
    assert len(primary)==8
    for r in primary:
        print(r['source'],r['panel'],r['pairing'],r['wins'],r['ties'],r['n'],
              round(r['accuracy'],5),round(r['adjusted'],5),r['passed'])

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='compare':compare(sys.argv[2])
    else:main(Path(sys.argv[1]),Path(sys.argv[2]))
