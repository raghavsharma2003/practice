"""Tests independent of any new answers, including a perfect but unusable contrast."""
from fractions import Fraction as F
from itertools import product
import numpy as np
from reason_stats import cells,assign
from reason_decide import contrast,decision,SEEDS

def fixture(mode,rev,policy):
    r={}
    # Identify the desired letter via an explicit bijection, independently
    # of the sign formula in the implementation.
    prompts=['first','second']
    texts=['a','b']
    gold=dict(zip(prompts,texts[::-1] if rev else texts))
    for p,j,k in cells(mode):
        pos=prompts[::-1] if p else prompts
        ans=texts[::-1] if j else texts
        right=ans.index(gold[pos[k]])
        g=1 if right==0 else -1
        z=policy(p,j,k,g)
        r[p,j,k]=dict(letter=(1 if z>0 else -1 if z<0 else 0),diff=F(z),
                      mass=1.,tokens=3,end='closed')
    return r

def run():
    for mode,rev in product(('shared','native'),(False,True)):
        def check(policy,pooled,literal,compliant=1):
            r=fixture(mode,rev,policy)
            x=assign(mode,r,rev,False)
            assert (x['pooled'],x['literal'],x['compliant'])==(pooled,literal,compliant)
            tie=assign(mode,r,rev,True)
            assert tie['pooled']==.5 and tie['literal']==compliant/2
            return r
        check(lambda p,j,k,g:g,1,1)
        check(lambda p,j,k,g:-g,0,0)
        check(lambda p,j,k,g:0,.5,0,0)
        check(lambda p,j,k,g:1000+g,1,.5)
        for which in range(3):
            check(lambda p,j,k,g:(-1)**[p,j,k][which],.5,.5)
        if mode=='native':
            r=fixture(mode,rev,lambda p,j,k,g:g)
            r[0,1,1]['end']='cap'
            q=assign(mode,r,rev,False)
            assert q['literal_low']==.75 and q['literal_high']==1
            assert q['pooled_low']==0 and q['pooled_high']==1
    draws=np.ones((100000,48),dtype=int)
    topics=np.arange(48).repeat(3)
    seeds=np.tile(SEEDS,48)
    for unit in [-2,-1,0,1]:
        d=contrast(np.full(len(seeds),unit/16),topics,seeds,draws,640)
        assert decision(d,'observer',True)['recovered']==(unit>=0)
        assert decision(d,'observer',True)['deficit']==(unit==-2)
        assert decision(d,'direct',True)['better']==(unit>0)
        assert not any(decision(d,'observer',False).values())
    print('PASS hidden mapping, bias, tie, nonletter, cap and interval tests')
if __name__=='__main__':run()
