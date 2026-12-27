"""Adversarial label sensitivity for forecast directions, holding all texts and predictions fixed."""
from pathlib import Path
from itertools import product
import sys
import numpy as np
from forecast_stats import compare,predictions,read,study,masked,ratings,shuffle,draws,NEW,correlation,write

def signed_counts(ix,votes):
    # Each answer has a single ballot, even when it occurs under many treatments.
    assert ix.ndim==3 and ix.shape[2]==2
    q=votes[ix]
    return q[...,0].astype(int)-q[...,1].astype(int)

def effects(ix,n):
    e=np.zeros((n,*ix.shape[:2]),dtype=np.int16)
    k,j=np.indices(ix.shape[:2])
    for r,s in enumerate((1,-1)):
        e[ix[:,:,r],k,j]+=s
    return e

def sensitivity(x,y,moves):
    # x: frozen mask score. y: unanimous self-minus-name vote counts.
    # moves: one row per disputed text, columns all masks. Only the unique
    # texts contributing to this arm are enumerated. Start from no disputed H.
    a=moves[moves.any(1)]
    assert len(a)<=24
    out=1.
    for i in range(0,2**len(a),4096):
        j=np.arange(i,min(2**len(a),i+4096))
        flags=(j[:,None]>>np.arange(len(a)))&1
        out=min(out,float(correlation(x,y+flags@a).min()))
    return len(a),out

def switches(x,y,changes):
    # One change reverses the binary label wherever the same display appeared.
    r=correlation(x,y+changes)
    u=x-x.mean()
    base=u@y
    change=changes@u
    bound=base+np.cumsum(np.sort(np.minimum(change,0)))
    possible=np.flatnonzero(bound<=0)
    return dict(worst_single=r.min(),flips_until_nonpositive=int(possible[0])+1 if len(possible) else None)

def bad_draws(x,v,moves,w,j):
    # Minimize covariance over *consistent* readings of each disputed display.
    # Topic counts and draw multiplicities are nonnegative integers.
    assert np.all((w*24-np.rint(w*24))**2<1e-15)
    def block(t):return t.reshape(*t.shape[:-1],24,2).sum(-1)
    b=block(v)
    vec=block(moves)
    nom=bad=0
    active=np.any(vec!=0,axis=(1,2))
    vec=vec[active]
    candidates=[]
    for i in range(0,len(w),2000):
        topics=np.rint(24*w[i:i+2000])
        freq=(j[i:i+2000,:,None]==np.arange(32)).sum(1)
        # Zero variance is a failure. Test the sign before normalizing.
        d=freq*(x-(freq@x/32)[:,None])
        z=np.einsum('bi,bi->b',d,topics@b.T)
        worst=z.copy()
        parts=[]
        for step in vec:
            parts.append(np.einsum('bi,bi->b',d,topics@step.T))
            worst+=np.minimum(0,parts[-1])
        candidates.append(np.column_stack([z,*parts])[worst<=1.e-10])
        nom+=np.count_nonzero(z<=1.e-10)
        bad+=np.count_nonzero(worst<=1.e-10)
    # An outcome-blind common coding may be used in every bootstrap draw.
    # Search every coding, evaluating only draws where a sign flip is possible.
    q=np.concatenate(candidates)
    assert len(q)==bad and len(vec)<=22
    maxbad=-1
    for i in range(0,2**len(vec),2048):
        j0=np.arange(i,min(2**len(vec),i+2048))
        flags=(j0[:,None]>>np.arange(len(vec)))&1
        impacts=(q[:,1:]@flags.T + q[:,:1] <= 0).sum(0)
        if impacts.max()>maxbad:
            maxbad=int(impacts.max())
            witness=flags[impacts.argmax()]
    choice=np.zeros(len(moves),int)
    choice[active]=witness
    return int(nom),int(bad),maxbad,choice

def run(m):
    pred=predictions(m)
    r,a,v,h=read(Path('outputs/forecast')/(m+'.broad.txt.gz'),m,expected=study(m))
    assert all(len(set(row['block'] for row in r[i:i+4]))==1 for i in range(0,96,4))
    lines=shuffle(masked(a),m)
    p=Path('review/forecast')/m
    labels=np.stack([ratings(lines,p,q)=='H' for q in ('','second')])
    yes=labels.all(0)
    disagree=labels[0]!=labels[1]
    key={l:i for i,l in enumerate(lines)}
    w,j=draws()
    rows=[]
    for arm,group in [('sign_1','sign'),('lag_8','sparse')]:
        x=np.array([pred[group,k] for k in NEW])
        ix=np.array([[key[s] for s in a['raw',arm,k]] for k in NEW]).reshape(32,48,2)
        v=signed_counts(ix,yes)
        all_effects=effects(ix,len(lines))
        assert np.array_equal(all_effects[yes].sum(0),v)
        y=v.sum(1)
        change=all_effects.sum(2)
        dis=all_effects[disagree]
        n,worst=sensitivity(x,y,change[disagree])
        item=switches(x,y,change*(1-2*yes[:,None]))
        nom,bad,mx,bits=bad_draws(x,v,dis,w,j)
        chosen=v+np.einsum('i,ijk->jk',bits,dis)
        adverse=compare(x,chosen,(w,j))
        if mx>=626:assert adverse['lower4']<=0
        row=dict(model=m,arm=arm,r=correlation(x,y),reader_one=correlation(x,signed_counts(ix,labels[0]).sum(1)),
                 reader_two=correlation(x,signed_counts(ix,labels[1]).sum(1)),
                 disputes=int(disagree.sum()),active_nonzero=n,worst_disputes=worst,**item,
                 original_nonpositive=nom,adverse_nonpositive=bad,fixed_max_nonpositive=mx,
                 max_witness=''.join(map(str,bits)),witness_lower4=adverse['lower4'],draws=len(w))
        print(row)
        rows.append(row)
    return rows

def test():
    gen=np.random.default_rng(31988)
    ix=gen.integers(10,size=(32,48,2))
    eff=effects(ix,10)
    y0=(np.arange(10)<4)
    v=signed_counts(ix,y0)
    changes=eff.sum(2)*(1-2*y0[:,None])
    u=gen.normal(size=32)
    for i in range(10):
        new=y0.copy()
        new[i]^=True
        assert np.array_equal(changes[i],(signed_counts(ix,new)-v).sum(1))
    w,j=draws()
    w,j=w[:200],j[:200]
    vals=[]
    for a in product([0,1],repeat=4):
        new=y0.copy()
        new[4:8]=a
        raw=signed_counts(ix,new)
        y=w@raw.reshape(32,24,2).sum(2).T
        vals.append(correlation(u[j],np.take_along_axis(y,j,axis=1)))
    nom,bad,mx,choice=bad_draws(u,v,eff[4:8],w,j)
    assert mx==max((v<=0).sum() for v in vals)
    assert nom==(vals[0]<=0).sum() and bad==(np.min(vals,axis=0)<=0).sum()
    print('PASS arbitrary single changes, exact enumeration versus adverse bootstrap signs')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:write([r for m in sys.argv[1:] for r in run(m)],Path('review/forecast/leverage.csv'))
