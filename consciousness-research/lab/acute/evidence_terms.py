"""Worst deletions in a conditional likelihood score. No deletion in model inputs."""
from pathlib import Path
from itertools import combinations
import sys,csv
import numpy as np
from triad_stats import data,masked,codes,shuffle,SEEDS,bootstrap,counts,write
from ratio_bounds import bounds

ROOT=Path('outputs/evidence')

def units(matrix,i,j):
    # Binary64 values are exact dyadic rationals. Use a shared denominator for
    # all four strings, preserving exact cancellation even in very close ties.
    pairs=[(i,i),(i,j),(j,j),(j,i)]
    z=[[float(v).as_integer_ratio() for v in matrix[r,s]] for r,s in pairs]
    d=max(b for row in z for a,b in row)
    assert not (d & (d-1))
    a,b,c,e=([x*(d//y) for x,y in row] for row in z)
    return [x-y for x,y in zip(a,b,strict=True)],[x-y for x,y in zip(c,e,strict=True)]

def score(x):
    return 2 if x>0 else int(x==0)

def curve(a,b):
    raw=sum(a)+sum(b)
    # For each side the largest removable sum of at most k terms is the
    # sum of its k largest positive terms, padded by zeros. Either k may be 0.
    left=sorted((max(x,0) for x in a),reverse=True)
    right=sorted((max(x,0) for x in b),reverse=True)
    assert len(left)==len(right)
    worst=[score(raw-sum(left[:k])-sum(right[:k])) for k in range(len(a)+1)]
    tail=[score(sum(a[k:])+sum(b[k:])) for k in range(len(a)+1)]
    assert worst==sorted(worst,reverse=True) and worst[0]==tail[0] and tail[-1]==1
    assert all(x<=y for x,y in zip(worst,tail,strict=True))
    return worst,tail

def population(m):
    raw=data(m)
    a=raw['display']
    labels=codes(shuffle(masked(dict(all=a.ravel().tolist())),m),Path('review/triad')/m)
    good=np.array([labels[v]==('H','H') for v in a[:,1].ravel()]).reshape(a[:,1].shape)
    active=np.argwhere((good&raw['passed'][:,1]).all(-1))
    assert len(active)==dict(H=794,R=193)[m]
    with Path(f'outputs/reporting/{m}.contrasts.csv').open() as f:
        table=list(csv.DictReader(f))
    assert len(table)==len(active)*3
    for ix,(s,r,q) in enumerate(active.tolist()):
        matrix=raw['lp'][s,1,r,q]
        assert matrix.shape==(3,3,12)
        for p,(i,j) in enumerate(combinations(range(3),2)):
            row=table[3*ix+p]
            assert [int(row[z]) for z in ('index','pair','seed','topic')]==[ix,p,SEEDS[s],q//8]
            a,b=units(matrix,i,j)
            worst,tail=curve(a,b)
            assert worst[0]==float(row['implicit'])*2,(m,ix,p,worst[0],row)
            yield dict(model=m,index=ix,pair=p,raw=worst[0],worst=worst[1],
                       **{v:score(int(row[v])) for v in 'xyz'},
                       seed=SEEDS[s],topic=q//8,
                       **{f'adv{k}':v for k,v in enumerate(worst)},
                       **{f'tail{k}':v for k,v in enumerate(tail)})

def summary(m,rows):
    w=counts(bootstrap('transfer'))
    for role in ['self','names']:
        chosen=[r for r in rows if (r['pair']==2)==(role=='names')]
        def column(k):return np.array([r[k] for r in chosen])
        topic=column('topic')
        seed=column('seed')
        den=2*(w@np.bincount(topic,minlength=48))
        valid=den>0
        for attack in ('adv','tail'):
            for k in range(13):
                result=column(f'{attack}{k}')
                for form,x in enumerate('xyz',1):
                    before=column(x)
                    diff=result-before
                    num=w@np.bincount(topic,weights=diff,minlength=48)
                    lo,hi,adj=bounds(num[valid],den[valid],240)
                    sub={f's{j}':diff[seed==j].mean()/2 for j in SEEDS}
                    passed=None
                    if (role,attack,k)==('self','adv',1):
                        passed=bool(10*diff.sum()>=len(diff) and adj>0 and min(sub.values())>0 and valid.all())
                        print(m,form,len(chosen),result.mean()/2,before.mean()/2,diff.mean()/2,adj,passed)
                    yield dict(model=m,role=role,attack=attack,k=k,form=form,n=len(chosen),
                               observer=result.mean()/2,direct=before.mean()/2,gap=diff.mean()/2,
                               lo=lo,hi=hi,adjusted=adj,empty=int((~valid).sum()),**sub,passed=passed)

def synthetic():
    from fractions import Fraction as F
    from random import Random
    g=Random(237)
    for length in range(1,8):
        for _ in range(50):
            x,y=([g.randint(-8,8) for _ in range(length)] for _ in range(2))
            def brute(v,k):
                return min(sum(v)-sum(c) for n in range(k+1) for c in combinations(v,n))
            assert curve(x,y)[0]==[score(brute(x,k)+brute(y,k)) for k in range(length+1)]
    a=np.zeros((2,2,3))
    a[0,0]=[-1.,-2**-70,0.]
    a[0,1]=[-1.,0.,0.]
    x,y=units(a,0,1)
    assert score(sum(x+y))==0 and F.from_float(a[0,0].sum())==F(-1)
    print('PASS subset enumeration and near tie')

def verify(path):
    with Path(path).open() as f:ref=list(csv.DictReader(f))
    for m in 'HR':
        with (ROOT/f'{m}.pairs.csv').open() as f:rows=list(csv.DictReader(f))
        def sort(data):
            return sorted((int(r['index']),int(r['pair']),*(int(r[z]) for z in ['raw','worst','x','y','z'])) for r in data if r['model']==m)
        assert len(rows)==3*dict(H=794,R=193)[m] and sort(rows)==sort(ref)
        print('PASS independent',m,len(rows),'pairs')

if __name__=='__main__':
    if sys.argv[1]=='test':synthetic()
    elif sys.argv[1]=='verify':verify(sys.argv[2])
    else:
        ROOT.mkdir(exist_ok=True)
        for m in sys.argv[1:]:
            rows=list(population(m))
            write(rows,ROOT/f'{m}.pairs.csv')
            write(list(summary(m,rows)),ROOT/f'{m}.curve.csv')
