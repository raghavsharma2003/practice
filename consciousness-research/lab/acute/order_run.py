"""Score the same response under both speaker assignments and both networks."""
from pathlib import Path
import json,sys,time
import numpy as np
import torch
from channel import loglaws
from channel_run import protocol
from physical import prepare,blocks,assign,load,Ledger

def auc(p,score):
    """P(score(S)>score(N)) plus half of the probability of a tie."""
    rank=score.argsort(1)
    y=score.gather(1,rank)
    a=p[:,0].gather(1,rank)
    b=p[:,1].gather(1,rank)
    boundary=y[:,:-1]!=y[:,1:]
    size=y.size(1)
    col=torch.arange(1,size,device=y.device)[None,:]
    split=boundary*col
    ends=torch.ones((len(y),1),device=y.device,dtype=torch.long)
    lo=torch.cat([ends*0,split],1).cummax(1).values
    hi=torch.cat([torch.where(boundary,col,size),ends*size],1).flip(1).cummin(1).values.flip(1)
    cdf=torch.cat([ends*0,b],1).cumsum(1)
    return (.5*a*(cdf.gather(1,lo)+cdf.gather(1,hi))).sum(1)

def exact(z0,z1):
    results=[]
    for x,y in zip(z0.split(8),z1.split(8),strict=True):
        p,q=[loglaws(z).exp() for z in [x,y]]
        f,g=[z[::2].double()-z[1::2].double() for z in [x,y]]
        results.append(torch.stack([auc(p,f),auc(q,g),auc(q,f),auc(p,g)],1))
    return torch.cat(results).cpu().numpy()

def follow(b,z,ids):
    scores=[]
    for seq in ids:
        cache=b.branch(False)
        prefix=b.prefix
        prob=[]
        cur=z
        for j,k in enumerate(seq.T):
            if j:
                next_token=seq[:,j-1].repeat_interleave(2)[:,None].contiguous()
                prefix=torch.cat([prefix,torch.ones_like(next_token)],1)
                cur,_=b.append(cache,next_token,prefix)
            p=loglaws(cur).gather(-1,k[:,None,None].expand(-1,2,1)).squeeze(-1)
            prob.append(p)
        del cache
        scores.append(torch.stack(prob,1))
    return torch.stack(scores).cpu().numpy()

@torch.inference_mode()
def run(m,path,data,dev='cuda'):
    spec=json.loads(str(data['spec']))
    assert str(data['model'])==m and (dev=='cpu' or spec==protocol(m))
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,_,rows,_=prepare(m,spec)
    model=load(m,1,dev)
    ids=torch.tensor(data['ids'],device=dev,dtype=torch.long)
    lp=data['lp']
    levels=data['levels']
    arms=[None]+spec['arms']
    assert tuple(ids.shape)==(len(arms),3,len(rows)//2,spec['horizon'])
    assert levels.shape==(len(arms),len(rows)) and np.array_equal(levels[:,::2],levels[:,1::2])
    assert not levels[0].any() and (levels[1]==arms[1]['rule'][-1]).all()
    assert np.isfinite(levels).all() and ((levels[1:]>0)&(levels[1:]<=spec['ceiling'])).all()
    first=np.full((len(arms)-1,len(rows)//2,4),np.nan)
    # Axis zero is the network scoring. The other network generated the sample.
    cross=np.full((2,*lp[1:].shape),np.nan)
    own=np.full_like(lp,np.nan)
    start=time.monotonic()
    for sl in blocks(rows):
        ix=slice(sl.start//2,sl.stop//2)
        def init(arm):
            ledger=Ledger(model,m,rows[sl],t,dev,arm,spec['width'])
            z,_=ledger.evaluate(ledger.batch(ledger.buffer,0))
            return ledger,z
        c,z=init(None)
        own[0,:,ix]=follow(c,z,ids[0,:,ix])
        for j,arm in enumerate(arms[1:],1):
            if j>1:arm=assign(arm,levels[j,sl].tolist())
            b,y=init(arm)
            first[j-1,ix]=exact(z,y)
            own[j,:,ix]=follow(b,y,ids[j,:,ix])
            cross[0,j-1,:,ix]=follow(c,z,ids[j,:,ix])
            cross[1,j-1,:,ix]=follow(b,y,ids[0,:,ix])
            assert b.n==[6,0] and not torch.stack(b.error[0]).any()
            del b,y
        assert c.n==[3*len(arms),0] and not torch.stack(c.error[0]).any()
        del c,z
        print(sl.start,'elapsed',round(time.monotonic()-start,2),'maximum',
              np.max(abs(own[:,:,ix]-lp[:,:,ix])),flush=True)
    assert all(np.isfinite(x).all() for x in [cross,first,own])
    np.savez_compressed(path/(m+'.order.npz'),first=first,cross=cross,own=own,
        special=np.array(t.all_special_ids))
    assert np.array_equal(own,lp)

def test():
    rng=np.random.default_rng(60816)
    p=torch.tensor(rng.dirichlet([.5]*31,size=(100,2)))
    z=torch.tensor(rng.integers(-4,5,size=(100,31)))
    z[0]=0
    v=(p[:,0,:,None]*p[:,1,None,:]*(1+torch.sign(z[:,:,None]-z[:,None,:]))/2).sum((1,2))
    torch.testing.assert_close(auc(p,z),v,atol=1.e-12,rtol=0)
    assert np.allclose(exact(p.log().flatten(0,1),p.log().flatten(0,1))[:,[0]],auc(p,p[:,0]/p[:,1]).numpy()[:,None])
    print('PASS 100 exact tied and continuous token comparisons')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':
        from order_inputs import pack
        data=pack(m,Path(sys.argv[2])/(m+'.rowdose.txt'),True)
        dest=Path(sys.argv[3])
        np.savez_compressed(dest/(m+'.npz'),**data)
        torch.set_num_threads(4)
        run(m,dest,data,'cpu')
    else:
        with np.load(Path('order_inputs')/(m+'.npz')) as data:run(m,Path(sys.argv[2]),data)
