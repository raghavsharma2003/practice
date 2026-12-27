"""Audit and match the sequence divergence of a one-choice intervention."""
import sys,json,gzip,time
from pathlib import Path
import numpy as np
import torch
from physical import prepare,assign,blocks
from model import load
from exact import Ledger
from rowdose import digest
from transfer_stories import settings,lock
from measure import scale

DOSES=(.25,1.,4.)

def path(m,j,source=None):
    return source/(m+'.rowdose.txt') if source else Path('outputs/transfer')/f'{m}.{j}.rowdose.txt.gz'

def spec(m,j,source=None):
    if not source:return settings(m,lock(m),j)
    with path(m,j,source).open() as f:return json.loads(next(f))['spec']

def key(arm):
    return (arm['control'],arm['seed']) if arm else ('clean',0)

def pack(m,j,source=None):
    s=spec(m,j,source)
    _,_,_,amount,_=digest(path(m,j,source),m,s,dev=bool(source))
    arms=[None]+s['arms']
    assert list(amount)==list(map(key,arms)) and arms[1]['control']=='lag_1'
    # Only fitted inputs are required. No target, winner or text measurements.
    a=np.asarray(list(amount.values()))
    assert not a[0].any() and (a[1]==arms[1]['rule'][-1]).all()
    assert np.isfinite(a).all() and a[2:].min()>0 and a[2:].max()<=s['ceiling']
    return dict(spec=json.dumps(s),amount=a)

def gap(c,z):
    lp=c.double().log_softmax(1)
    return (lp.exp()*(lp-z.double().log_softmax(1))).sum(1)

def competitor(c,levels):
    i=c.argmax(1)
    j=c.scatter(1,i[:,None],-torch.inf).argmax(1)
    idx=torch.arange(len(c),device=c.device)
    lp=c.double().log_softmax(1)
    u,v=lp[idx,i].exp(),lp[idx,j].exp()
    d=c[idx,i].double()-c[idx,j].double()
    mass=u+v
    assert (v>0).all() and (u>=v).all()
    def sp(x):return torch.logaddexp(x,torch.zeros_like(x))
    def cost(t):return u*t+mass*(sp(d-t)-sp(d))
    threshold=cost(d)
    direct=u*torch.log(2*u/mass)+v*torch.log(2*v/mass)
    torch.testing.assert_close(threshold,direct,atol=1e-12,rtol=1e-12)
    hi=d+1+(levels+mass*sp(d))/u
    lo=torch.zeros_like(hi)
    assert (cost(hi)>levels).all()
    for _ in range(60):
        t=(lo+hi)*.5
        less=cost(t)<levels
        lo=torch.where(less,t,lo)
        hi=torch.where(less,hi,t)
    t=(lo+hi)*.5
    won=torch.where(levels>threshold,j,i)
    won=torch.where(levels==threshold,torch.minimum(i,j),won)
    assert (cost(t)-levels).abs().max()<1e-9
    assert ((levels-threshold).abs().lt(1e-12)|((t>d)==(won==j))).all()
    return dict(winner=i.tolist(),second=j.tolist(),top=u.tolist(),next=v.tolist(),threshold=threshold.tolist(),
                tilt=t.tolist(),kl=cost(t).tolist(),choices=won.tolist())

def calibrate(c,z,levels,full):
    ids=[]
    alpha=[]
    divergence=[]
    for i,target in enumerate(levels):
        if full and DOSES[i]==1:
            y,a=z,torch.ones_like(target)
        else:y,a=scale(c,z,target)
        actual=gap(c,y)
        assert (actual-target).abs().max()<1.e-6 and a.min()>0
        ids.append(y.argmax(1).tolist())
        alpha.append(a.tolist())
        divergence.append(actual.tolist())
    return dict(choices=ids,alpha=alpha,kl=divergence)

def unique(choices):
    # Keep batch shape. Repeat clean choice for the unused places.
    by_row=[list(dict.fromkeys(v)) for v in zip(*choices,strict=True)]
    return [[v[j] if j<len(v) else v[0] for v in by_row] for j in range(max(map(len,by_row)))]

@torch.inference_mode()
def collect(m,dest,smoke=None):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    dev='cpu' if smoke else 'cuda'
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.price.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        for j in range(1 if smoke else 2):
            a=pack(m,j,smoke) if smoke else np.load(Path('price_inputs')/f'{m}.{j}.npz')
            s=spec(m,j,smoke)
            assert json.loads(str(a['spec']))==s
            amounts=a['amount']
            t,_,rows,_=prepare(m,s)
            emit(dict(model=m,half=j,spec=s,levels=DOSES))
            assert amounts.shape==(len(s['arms'])+1,len(rows))
            for sl in blocks(rows):
                def init(arm):
                    b=Ledger(model,m,rows[sl],t,dev,arm,s['width'])
                    z,_=b.evaluate(b.batch(b.buffer,0))
                    return b,z
                original,c=init(None)
                alternatives=[c.argmax(1).tolist()]
                reports=[]
                for i,arm in enumerate(s['arms'],1):
                    if i>1:arm=assign(arm,amounts[i,sl].tolist())
                    state,z=init(arm)
                    raw=gap(c,z)
                    if i==1:
                        assert raw.min()>0
                        levels=torch.stack([v*raw for v in DOSES])
                        rival=competitor(c,levels)
                        alternatives.extend(rival['choices'])
                    stats=calibrate(c,z,levels,i==1)
                    alternatives.extend(stats['choices'])
                    reports.append(dict(arm=arm,winner=z.argmax(1).tolist(),raw=raw.tolist(),**stats))
                    del state,z
                del levels,c
                first=unique(alternatives)
                generated=[original.story(torch.tensor(ix,device=dev),s['length'])['ids'] for ix in first]
                assert original.n==[len(first),0] and not torch.stack(original.error[0]).any()
                emit(dict(offset=sl.start,rival=rival,reports=reports,ids=generated))
                del original
                print('price',j,sl.start,len(first),round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

def test():
    rng=np.random.default_rng(90481)
    c=torch.tensor(rng.normal(size=(43,91)))
    c[0]=0.
    c[1,2:4]=31.
    c[2,5]=28.
    d=torch.tensor(rng.normal(size=(43,91)))
    budget=torch.tensor([.0001,.12,1.])[:,None].double().expand(3,len(c))
    r=competitor(c,budget)
    lp=c.log_softmax(1)
    for k,row in enumerate(r['tilt']):
        z=lp.clone()
        for j,t in enumerate(row):
            pair=[r['winner'][j],r['second'][j]]
            x=lp[j,pair]
            w=x.clone()
            w[0]-=t
            z[j,pair]=w.log_softmax(0)+x.logsumexp(0)
        torch.testing.assert_close(gap(c,z),budget[k],atol=1e-11,rtol=0)
        assert z.argmax(1).tolist()==r['choices'][k]
    ties=torch.tensor([[1.,2.,0.],[2.,1.,1.]],dtype=torch.float64)
    h=competitor(ties,torch.ones((1,2)))['threshold']
    edge=competitor(ties,torch.tensor([h],dtype=torch.double))
    assert edge['second']==[0,1] and edge['choices']==[[0,0]]
    est=calibrate(c,c+d,budget,False)
    np.testing.assert_allclose(est['kl'],budget.numpy(),atol=1e-6)
    a=torch.tensor(.73,dtype=torch.double,requires_grad=True)
    actual=torch.autograd.grad(gap(c,c+a*d).sum(),a)[0]
    analytic=((torch.softmax(c+a*d,1)-torch.softmax(c,1))*d).sum()
    torch.testing.assert_close(actual,analytic)
    assert unique([[1,2],[9,2],[9,8],[7,2]])==[[1,2],[9,8],[7,2]]
    print('PASS ties, complete distribution costs, forward derivative, rowwise unique candidates')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif len(sys.argv)==2:
        dest=Path('price_inputs')
        dest.mkdir(exist_ok=True)
        for j in range(2):
            p=pack(m,j)
            np.savez_compressed(dest/f'{m}.{j}.npz',**p)
            print(m,j,p['amount'].shape)
    else:collect(m,Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
