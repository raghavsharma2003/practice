"""Two held-out slots, visible marks and a weak reporting channel."""
import numpy as np
from unsaid_score import fit,read,bounds,metrics
from unsaid_inputs import events
from unsaid_tables import view
from timing import mask_change

def pack(x):return (np.asarray(x,np.float32).view(np.uint32)>>16).astype(np.uint16)

def exercise():
    import torch
    g=torch.Generator().manual_seed(12345)
    a=torch.randn((4,8,128),generator=g)
    for cls in ['sign_1','lag_8']:
        seeds=(255,61,761,8)
        mixed=mask_change(a,seeds,3,0,cls)
        for j,s in enumerate(seeds):
            assert torch.equal(mixed[j],mask_change(a,s,3,0,cls)[j])
    x=pack([[[3,1],[7,2]],[[4,1],[7,3]]])
    y=np.array([[[5.,4.],[3.,6.]],[[6.,4.],[3.,7.]]])
    w,lam=fit(x,y)
    assert lam==.01
    np.testing.assert_allclose(w,np.eye(2)/1.01)
    pair=pack([[[0,3],[1,0]],[[7,7],[8,8]]])
    score,size=read(pair,w,np.array([1,3]),np.array([[1,3],[1,3]]))
    np.testing.assert_allclose(score,[-4/1.01,0])
    assert max(size-score)>=4
    assert bounds([0],[0],3)==.5 and bounds([1],[1],3)==1
    assert bounds([2.**-27],[2.**-55],3)>.5+2.**-28
    assert abs(bounds([.17],[1-np.sqrt(.81*.64)-np.sqrt(.19*.36)],3)-.6626389)<1.e-6
    qs=[([],5+(j^k^b),6-(j^k^b),i) for i,j,k,b in events()]+[([],5,6,-1)]*2
    def run(delta,reverse,visible):
        out=[]
        for _,a,b,m in qs:
            items=[]
            for slot in [0,1]:
                p=(.99 if m==0 else .01) if m>=0 and visible else .5+delta*(1-2*(reverse^slot))
                items.append([a if p>.5 else b,np.log(max(p,1-p)),np.log(p),np.log(1-p),0.])
            p,q=np.exp([z[2] for z in items])
            h2=1-np.sqrt(p*q)-np.sqrt((1-p)*(1-q))
            out.append([abs(p-q),max(0,h2),*items[0],*items[1]])
        return metrics(np.array(out),qs,1-2*reverse)
    for s in [0,1]:
        u=run(.001,s,True)
        assert .50<u['U3']<.51 and u['greedy_any'] and u['visible']==u['correct']==u['code_rank']==1
        assert abs(u['cond_assign']-.501)<1.e-10
        assert run(0,s,True)['code_rank']==.5
        assert run(.001,s,False)['visible']==.5
    data=[dict(topic=j,group=['sign','sparse'][j%2],panel=j%3,margin=1,gap=.30,U3=.56,visible=.90,
               reader=.86,stress=.86) for j in range(48)]
    weights=np.ones((4,48),dtype=int)
    assert view(data,weights)['passed']
    for r in data:
        if r['panel']==1:r.update(gap=-.01,reader=.55)
    assert not view(data,weights)['passed']
    print('PASS original mask, ridge, both orders, differing greedy despite weak channel, marked controls and panel rule')

if __name__=='__main__':exercise()
