"""Question dependence of a hypothetical table explanation under arbitrary omission.
No averaging over relation-specific word pairs before bounding. See INFO.md.
"""
import json,sys
from pathlib import Path
from itertools import product
import numpy as np
from scipy.special import rel_entr
from scipy.optimize import minimize

tables=np.array([[u,v,u^v] for u,v in product(range(2),repeat=2)],float)
A=np.tile(tables.T,(2,1))
def bern(p,q):return (rel_entr(p,q)+rel_entr(1-p,1-q))/np.log(2)

def solve(labels):
    assert labels.shape==(6,2) and np.all(labels>=0) and np.all(labels.sum(1)<=1.)
    lower=labels[:,1]
    upper=1-labels[:,0]
    assert np.all(lower>=0) and np.all(lower<=upper+1e-12)
    upper=np.maximum(upper,lower)
    assert np.all(upper<=1)
    # At a feasible prior both class masses are positive. Handle roundoff
    # and SLSQP infeasible trial steps with a supporting affine extension.
    def f(prior):
        m=A@prior
        q=np.clip(m,1e-12,1.-1e-12)
        p=np.clip(q,lower,upper)
        slope=(q-p)/(q*(1-q)*np.log(2))
        val=bern(p,q)+slope*(m-q)
        return val.mean(),slope@A/len(p)
    sol=minimize(f,np.full(4,.25),jac=True,method='SLSQP',bounds=[(2e-11,1.)]*4,
            constraints=dict(type='eq',fun=lambda x:x.sum()-1,jac=lambda x:np.ones_like(x)),
            options=dict(ftol=1e-14,maxiter=500))
    prior=np.maximum(sol.x,2e-11)
    prior/=prior.sum()
    val,grad=f(prior)
    dual=max(0.,val+grad.min()-grad@prior)
    # Exhibit the posterior and check its information independently.
    q=A@prior
    assert q.min()>1e-12 and q.max()<1.-1e-12
    p=np.clip(q,lower,upper)
    posterior=prior*(A*(p/q)[:,None]+(1-A)*((1-p)/(1-q))[:,None])
    assert np.allclose(posterior.sum(1),1,atol=1e-6,rtol=0)
    assert np.allclose((posterior*A).sum(1),p,atol=1e-10,rtol=0)
    mi=rel_entr(posterior,posterior.mean(0)).sum()/6/np.log(2)
    assert dual-1e-8<=mi<=val+1e-8
    assert -1e-10<=val-dual<1e-5,(sol.message,val,dual)
    return dict(lower_bits=dual,upper_bits=val,posterior=posterior.tolist(),prior=prior.tolist())

def by_source(labels):
    # Each row is a source and each column is a relation.
    data=labels.reshape(2,3,2)
    low=data[:,:,1].max(0)
    high=1-data[:,:,0].max(0)
    mean=(low+high)/2
    return np.where(low>high,(bern(low,mean)+bern(high,mean))/2,0.)

def run(m,folder):
    blocks=json.loads((Path(folder)/f'{m}.triangle.json').read_text())['blocks']
    result={}
    for arm in ['clean','donor','keys','values','joint']:
        raw=np.array([[r[arm]['raw'] for r in b['rows'][:6]] for b in blocks])
        W=raw[:,:,1].mean()
        cases=[solve(x) for x in raw]
        lo,hi=np.array([[e['lower_bits'],e['upper_bits']] for e in cases]).T
        bound=bern(max(W,2/3),2/3)
        assert bound<=hi.mean()+1e-10
        avg=np.tile(raw.reshape(16,2,3,2).mean(1),(1,2,1))
        rel=[solve(x) for x in avg]
        source_cost=np.stack([by_source(x) for x in raw])
        assert all(t['lower_bits']+s.mean()<=c['upper_bits']+1e-8 for t,s,c in zip(rel,source_cost,cases))
        relation=[np.mean([v[k] for v in rel]) for k in ['lower_bits','upper_bits']]
        assert relation[1]+1e-8>=bound
        odds='infinite' if W==1 else W/(2*(1-W)) if W>2/3 else None
        result[arm]=dict(scalar_bound_bits=bound,odds_bound=odds,
                 relation_bits=relation,source_by_relation=source_cost.mean(0).tolist(),
                 source_bits=source_cost.mean(),
                 mean_bits=[lo.mean(),hi.mean()],max_gap=(hi-lo).max(),cases=cases)
        print(m,arm,round(bound,6),np.round(result[arm]['mean_bits'],8),round((hi-lo).max(),9))
    (Path(folder)/f'{m}.info.json').write_text(json.dumps(result,indent=1,sort_keys=True,allow_nan=False)+'\n')

def test():
    for w in [.7,.8,.9,.99,1.]:
        b=bern(w,2/3)
        case=solve(np.tile([1-w,w],(6,1)))
        assert case['lower_bits']-1e-9<=b<=case['upper_bits']+1e-9
    for v in tables:
        p=np.tile(v,2)
        assert solve(np.column_stack([1-p,p]))['upper_bits']<1e-7

if __name__=='__main__':
    test()
    for m in 'gq':run(m,sys.argv[1])
