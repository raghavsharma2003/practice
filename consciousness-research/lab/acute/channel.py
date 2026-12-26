"""How many bits about the designated speaker reach a continuation?"""
import math
import numpy as np
import torch
from serial import materialize

SEEDS=[18473,21787,35911]

def loglaws(z):
    assert z.ndim==2 and z.shape[0]%2==0
    return z.double().log_softmax(-1).reshape(-1,2,z.shape[-1])

def information(z):
    p=loglaws(z)
    m=torch.logsumexp(p,dim=1,keepdim=True)-math.log(2.)
    return (p.exp()*(p-m)).sum((1,2))/(2*math.log(2.))

def uniforms(seed,first,n,length):
    # Pairs are indexed globally. Independent of the treatment, batch, speaker and tokens.
    return np.array([np.random.default_rng([seed,i]).random(length) for i in range(first,first+n)])

def step(z,odds,u):
    lp=loglaws(z)
    w=torch.sigmoid(odds)[:,None]
    # p(y|prefix) under the actual posterior over the two original prompts.
    p=lp.exp()
    mixture=w*p[:,0]+(1-w)*p[:,1]
    cdf=mixture.cumsum(1)
    token=torch.searchsorted(cdf,u[:,None].contiguous(),right=True).clamp_max(z.shape[-1]-1)
    # Fresh execution checks the selected ID by counting, without binary search.
    # Also reject any draw silently mapped to the last entry after an overflow.
    count=(cdf<=u[:,None]).sum(1)
    assert torch.equal(count,token[:,0])
    lower=torch.gather(cdf,1,(token-1).clamp_min(0)).masked_fill(token==0,0.)
    upper=torch.gather(cdf,1,token)
    likelihood=lp.gather(-1,token[:,None,:].expand(-1,2,1)).squeeze(-1)
    return token[:,0],torch.cat((lower,upper,likelihood),1)

def sample(b,z,start,seed,length):
    cache=b.branch(False)
    mask=b.prefix
    n=len(z)//2
    uniform=torch.tensor(uniforms(seed,start,n,length),device=z.device)
    odds=torch.zeros(n,dtype=torch.float64,device=z.device)
    ids,trace=[],[]
    for j in range(length):
        if j:
            mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
            z,_=b.append(cache,ids[-1].repeat_interleave(2)[:,None].contiguous(),mask)
        token,x=step(z,odds,uniform[:,j])
        ids.append(token)
        trace.append(x)
        odds=odds+(x[:,2]-x[:,3])
    return dict(seed=seed,ids=torch.stack(ids,1).tolist(),trace=torch.stack(trace,1).tolist())

def observe(b,z,scripts,offset,spec):
    req=materialize(scripts,[],b.t,b.dev,b.width)
    report,_=b.evaluate(req,False)
    return dict(first=information(z).tolist(),report=information(report).tolist(),
                report_top=report.argmax(1).tolist(),
                samples=[sample(b,z,offset//2,k,spec['horizon']) for k in spec['samplers']])

def entropy_drop(logodds):
    q=np.stack([logodds,-logodds],axis=-1)
    logp=-np.logaddexp(0.,-q)
    return 1+(np.exp(logp)*logp).sum(-1)/np.log(2.)

def audit(data,first,count,t,spec,include_tv=False):
    # The terminating symbol itself conveys information. The clock then stops.
    n=count//2
    length=spec['horizon']
    result={}
    for k in ['first','report']:
        x=np.array(data[k])
        assert x.shape==(n,) and np.isfinite(x).all() and x.min()>-1.e-10 and x.max()<1+1.e-10
        result[k]=x
    for seed,s in zip(spec['samplers'],data['samples'],strict=True):
        assert s['seed']==seed
        ids=np.array(s['ids'])
        trace=np.array(s['trace'])
        assert ids.shape==(n,length) and trace.shape==(n,length,4)
        assert np.isfinite(trace).all() and ids.dtype.kind in 'iu' and ids.min()>=0
        if 'vocab_size' in spec:assert ids.max()<spec['vocab_size']
        u=uniforms(seed,first//2,n,length)
        lo,hi,a,b=np.moveaxis(trace,-1,0)
        assert (lo<=u).all() and (u<hi+1.e-12).all() and (hi>=lo).all()
        assert lo.min()>=0 and hi.max()<=1+1.e-10 and a.max()<=1.e-9 and b.max()<=1.e-9
        delta=a-b
        odds=np.cumsum(delta,axis=1)
        prev=np.column_stack([np.zeros(n),odds[:,:-1]])
        post=np.exp(-np.logaddexp(0.,-prev))
        assert np.max(abs(hi-lo-(post*np.exp(a)+(1-post)*np.exp(b))))<1.e-10
        stop=np.isin(ids,t.all_special_ids)
        active=np.cumsum(stop,axis=1)-stop==0
        result[seed]=entropy_drop(np.cumsum(delta*active,axis=1))
        if include_tv:result["tv"+str(seed)]=np.abs(np.tanh((delta*active).sum(1)/2))
    return result
