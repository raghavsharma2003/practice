"""Small enumerable languages. Context can change information with identical token marginals."""
import math
from itertools import product
import numpy as np
import torch
from channel import step,information,entropy_drop,uniforms,audit
from rowdose import mean_dose,expand

def logits(p):
    return torch.tensor(p,dtype=torch.float64).log()

def example():
    # The first token reveals nothing. Whether the second repeats it reveals the cue.
    fair=logits([[.5,.5],[.5,.5]])
    assert abs(float(information(fair)))<1e-12
    h2=-.9*math.log2(.9)-.1*math.log2(.1)
    for a,b in product(range(2),repeat=2):
        second=logits([[.9,.1],[.1,.9]]) if not a else logits([[.1,.9],[.9,.1]])
        assert abs(float(information(second))-(1-h2))<1.e-12
        d=float(second[0,b]-second[1,b])
        assert abs(entropy_drop(np.array(d))-(1-h2))<1.e-12
    # The third token requires posterior weighting, which a 50:50 remix would get wrong.
    z=logits([[.9,.1],[.1,.9]])
    odds=torch.tensor([math.log(9.)],dtype=torch.float64)
    for u,token in [(.51,0),(.81,0),(.83,1)]:
        draw,x=step(z,odds,torch.tensor([u],dtype=torch.float64))
        assert draw.item()==token and abs(float(x[0,1-token])-.82)<1e-12

def test():
    class Tokenizer:
        all_special_ids=[0]
    # Non-symmetric channel. Enumerate the exact probabilities of every sequence.
    p=np.array([[.25,.75],[.9,.1]])
    exact=0.
    for y in product(range(2),repeat=3):
        prob=np.prod(p[:,y],axis=1)
        exact+=.5*np.sum(prob*np.log2(prob/prob.mean()))
    n=40000
    odds=torch.zeros(n,dtype=torch.float64)
    seq=[]
    u=uniforms(2321,7,n,3)
    for j in range(3):
        token,x=step(logits(np.tile(p,(n,1))),odds,torch.tensor(u[:,j]))
        odds+=x[:,2]-x[:,3]
        seq.append((token.numpy(),x.numpy()))
    emp=entropy_drop(odds.numpy())
    assert abs(emp.mean()-exact)<.006
    data=dict(first=[0.]*n,report=[1.]*n,samples=[dict(seed=2321,
        ids=np.stack([t for t,x in seq],1),trace=np.stack([x for t,x in seq],1))])
    result=audit(data,14,2*n,Tokenizer(),dict(horizon=3,samplers=[2321]))
    stopped=seq[0][0]==0
    assert np.array_equal(result[2321][stopped,0],result[2321][stopped,2])
    assert np.isclose(result[2321][:,0].mean(),float(information(logits(p))),atol=.006)
    data['samples'][0]['trace'][1,1,2]-=.1
    try:audit(data,14,2*n,Tokenizer(),dict(horizon=3,samplers=[2321]))
    except AssertionError:pass
    else:raise ValueError('accepted a corrupt likelihood')
    spec=dict(bank='paired')
    assert np.array_equal(expand(mean_dose(np.arange(8.).reshape(4,2),spec),spec),[1.5,1.5,5.5,5.5])
    print('exact and estimated',exact,emp.mean(),'PASS')

if __name__=='__main__':
    example()
    test()
