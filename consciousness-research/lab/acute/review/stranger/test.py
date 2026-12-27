import itertools,random,math
import numpy as np
import check
import stranger, stranger_stats as a
from triad_stats import scores, assignment
from collections import Counter
import torch
class Tiny:
    def __call__(self,input_ids,attention_mask,use_cache):
        assert not use_cache
        self.last_hidden_state=torch.nn.functional.one_hot((input_ids*attention_mask).cumsum(1)%9, num_classes=9)
        return self
rng=np.random.default_rng(99)
W=torch.tensor(rng.normal(size=(10,9)),dtype=torch.float32)
rows=[dict(p=[list(rng.integers(10,size=n)) for k in range(3)],s=list(rng.integers(10,size=m))) for n,m in [(3,1),(32,64),(10,0),(8,4),(30,32),(17,13)]]
for batch in stranger.batches(rows,3):
    actual=stranger.readout(Tiny(),W,stranger.pack(rows,batch),'cpu')
    for j,i in enumerate(batch):
        for k,p in enumerate(rows[i]['p']):
            s=rows[i]['s']
            expected=[float(W[:,sum(p+s[:m])%9].double().log_softmax(0)[y]) for m,y in enumerate(s)]
            np.testing.assert_allclose(actual[j*3+k],expected,atol=1e-13,rtol=0)
print('pack/readout pass')
w=check.weights(1000)
assert np.array_equal(w,a.counts(a.bootstrap('transfer'))[:len(w)])
print('weights pass')
rng=np.random.default_rng(2026)
random.seed(0)
for mode,n in enumerate([3,8,47,300,1000,500,1500,0]):
    keys=list(range(1000))
    tables=[{k:-rng.integers(1,12,size=(3,1+k%6)).astype(float) for k in keys} for i in range(2)]
    if mode==5:
        for k in keys:
            tables[1][k]=rng.uniform(-10,-2,size=tables[1][k].shape)
    elif mode==6:
        for k in keys:
            tables[1][k][k%3,:]=0
    lp=np.array([[t[k].sum(1) for k in keys] for t in tables])
    valids=rng.random(len(keys))>(.2 if mode in [0,1,2,3] else .001)
    valid={k for k,v in enumerate(valids) if v}
    events=random.sample(list(itertools.product(range(3),range(2),range(384))),n)
    rows={t:random.choices(keys,k=3) if mode!=6 else [3*random.randrange(300)+k for k in range(3)] for t in events}
    lookup={k:k for k in keys}
    for src,dec in ['HR','RH','HH']:
        result=list(a.trial(src,dec,rows,lookup,(lp,valids),w))
        have={(src,dec,z['scorer'],z['stat']):{k:str(v) if v is not None else '' for k,v in z.items()} for z in result}
        checkrows={(check.seeds[i],r,q):v for (i,r,q),v in rows.items()}
        want=dict(check.test_cross(src,dec,checkrows,tables,valid,w))
        print('trial match',n,check.compare(have,want))
# Exhaust all observed numeric ties on 3x3 binary log-score matrices, and all candidate label assignments under exchangeability.
ll=np.asarray(list(itertools.product([-1.,-2.],repeat=9))).reshape((-1,3,3))
v=scores(ll)
for i,x in enumerate(ll):
    assert check.decisions(x)=={k:a[i] for k,a in v.items()}
    rates=[check.decisions(x[list(p)]) for p in check.perms]
    for k,u in dict(S=.5,N=.5,S_minus_N=0,identify=1/3,complete=1/6).items():
        assert math.isclose(sum(r[k] for r in rates)/6,u,abs_tol=1e-12)
print('all binary ties and null pass')
for n in (0,30,350,2100):
    h=np.zeros((3,5,2,384,3),bool)
    rows=random.sample(list(itertools.product(check.seeds,[0,1],range(384))),n)
    for seed,rep,q in rows: h[check.seeds.index(seed),1,rep,q,:]=True
    ll=rng.uniform(-10.,0.,size=(3,5,2,384,3,3,12))
    ll[...,0,0,:]=-.1
    data=dict(passed=h,ids=np.ones((*h.shape,16),int),lp=ll)
    for stat,gate in [('S',(.7,.5,1)),('S_minus_N',(.1,0,2))]:
        test=next(z for z in assignment(data,h,w) if z['passed'] is not None and z['metric']==stat)
        x=[check.decisions(ll[check.seeds.index(s),1,r,q].sum(-1))[stat] for s,r,q in rows]
        z=check.summary(rows,x,0,w,gate,True)
        for a,b in [('n','n'),('empty','empty'),('mean','mean'),('lo','lo'),('hi','hi'),('lower8','lower12'),('hoeffding','conditional'),('passed','passed')]:
            assert test[a]==z[b] or math.isclose(test[a],z[b],abs_tol=2e-12), (a,b,test[a],z[b])
print('prerequisite pass')
