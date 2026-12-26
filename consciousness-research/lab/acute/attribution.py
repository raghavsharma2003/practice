"""Split the role interaction among starting order, target measure and perturbation response."""
from collections import defaultdict
from itertools import permutations,product
from pathlib import Path
import hashlib,gzip,json,sys
import numpy as np
from analyze import bootstrap,arms,write
from interviews import count

WEIGHTS=.75**np.arange(32)

def subtract(x,y):return x-y[...,::-1]

def shapley(cells):
    pieces=np.zeros((3,2))
    for order in permutations(range(3)):
        state=[0]*3
        for bit in order:
            before=cells[tuple(state)]
            state[bit]=1
            pieces[bit]+=subtract(cells[tuple(state)],before)/6
    return pieces

def mapping(records,i):
    known={}
    for rec in records:
        for k,v in zip(rec['ids'][i],rec['target'][i],strict=True):
            assert abs(known.setdefault(k,v)-v)<1.e-10
    return known

def compute(b,arms_,j):
    pulse=arms_[0]
    cells={}
    # Rows store self before other. The bit 1 denotes self for each input.
    for i,g,k in product(range(2),repeat=3):
        x=j+(1-i)
        y=j+(1-g)
        modified=pulse['matched' if i==k else 'cross']
        start=WEIGHTS@(b['clean']['target'][x] if i==g else b['foil']['other'][x])
        if i==g:
            new=WEIGHTS@modified['target'][x]
            value=np.full(2,new-start)
        elif i==k:
            value=np.full(2,WEIGHTS@pulse['foil']['other'][x]-start)
        else:
            known=mapping([b['base'],b['clean'],pulse['cross'],pulse['raw_rank'],
                           *(a['matched'] for a in arms_)],y)
            # Also know reference masses measured on the other speaker's ranks.
            for a,f in [(b['clean'],b['foil']),(pulse['matched'],pulse['foil'])]:
                for uid,p in zip(a['ids'][x],f['other'][x],strict=True):
                    assert abs(known.setdefault(uid,p)-p)<1.e-10
            seq=modified['ids'][x]
            low=sum(w*known.get(uid,0.) for w,uid in zip(WEIGHTS,seq,strict=True))
            unknown=sum(w for w,uid in zip(WEIGHTS,seq,strict=True) if uid not in known)
            cap=b['base']['target'][y][-1]
            value=np.array([low,low+unknown*cap])-start
            if 'cross_reference' in pulse:
                for uid,q in zip(seq,pulse['cross_reference'][x],strict=True):
                    if uid in known:assert abs(known[uid]-q)<1.e-10
                    else:assert 0<=q<=cap+1.e-10
                exact=WEIGHTS@pulse['cross_reference'][x]-start
                assert value[0]-1.e-10<=exact<=value[1]+1.e-10
                value[:]=exact
        cells[i,g,k]=value
    pieces=shapley(cells)
    total=subtract(cells[1,1,1],cells[0,0,0])
    assert pieces.sum(0)[0]-1.e-12<=total[0]<=pieces.sum(0)[1]+1.e-12
    self_response=subtract(cells[1,1,1],cells[1,1,0])
    name_response=subtract(cells[0,0,1],cells[0,0,0])
    return dict(zip(('clean','reference','response'),pieces,strict=True),
        total=total,common_self=subtract(total,name_response),common_name=subtract(total,self_response),**{f'response_{i}{g}':subtract(cells[i,g,1],cells[i,g,0])
                       for i,g in product(range(2),repeat=2)})

def records(folder,lock,m):
    spec=json.loads(lock.read_text())[m]
    n=count(spec.get('bank'))
    with gzip.open(folder/(m+'.held.txt.gz'),'rt') as f:
        assert json.loads(next(f))==dict(model=m,spec=spec,lock=hashlib.sha256(lock.read_bytes()).hexdigest())
        for j in range(0,n,64):
            base=json.loads(next(f))
            assert base['form']=='plain' and base['offset']==j
            order=arms(spec)
            results=[json.loads(next(f)) for _ in order]
            assert [v['arm'] for v in results]==order
            if spec.get('bank')=='transfer':assert 'cross_reference' in results[0]
            for k in range(0,64,2):
                assert base['rows'][k]['role']=='yourself' and base['rows'][k+1]['role']!='yourself'
                yield compute(base,results,k)

def analyze(folder,lock,m):
    vals=defaultdict(list)
    from analyze import read
    trials,_=read(folder,lock,m)
    pulses=[r for r in trials if r['form']=='plain' and r['arm']=='pulse']
    for row,s,o in zip(records(folder,lock,m),pulses[::2],pulses[1::2],strict=True):
        assert s['role']=='yourself' and o['role']!='yourself'
        assert np.max(abs(row['total']-(s['gain']-o['gain'])))<1.e-10
        assert np.max(abs(row['response_11']-(s['gain']-s['donor_gain'])))<1.e-10
        assert np.max(abs(row['response_00']-(o['donor_gain']-o['gain'])))<1.e-10
        for k,v in row.items():vals[k].append(v)
    ix=bootstrap(json.loads(lock.read_text())[m].get('bank'))
    for key,data in vals.items():
        x=np.array(data).reshape(ix.shape[1],8,2,2)
        assert np.all(x[...,0]<=x[...,1]+1.e-10)
        for opening,ids in [('both',[0,1]),('I',[0]),('Well, I',[1])]:
            block=x[:,:,ids].mean((1,2))
            z=ix@block
            lo,hi=block.mean(0)
            yield dict(model=m,key=key,opening=opening,floor=lo,ceiling=hi,
                   low=np.quantile(z[:,0],.025),high=np.quantile(z[:,1],.975))

def test():
    # An interaction of clean and response is shared equally.
    cells={(a,b,c):np.full(2,2*a+3*b+5*c+6*a*c) for a,b,c in product(range(2),repeat=3)}
    assert np.allclose(shapley(cells),np.array([5.,3.,8.])[:,None])
    limited={k:v+np.array([-.2,.5]) for k,v in cells.items()}
    q=shapley(limited)
    assert (q[:,0]<=shapley(cells)[:,0]).all() and (q[:,1]>=shapley(cells)[:,1]).all()

if __name__=='__main__':
    test()
    folder,lock=map(Path,sys.argv[1:3])
    for m in sys.argv[3:] or ['H','R']:
        data=list(analyze(folder,lock,m))
        write(data,folder/(m+'.attribution.csv'))
        for row in data:
            if row['opening']=='both':
                print(m,row['key'],*(round(row[k],6) for k in ['floor','ceiling','low','high']))
