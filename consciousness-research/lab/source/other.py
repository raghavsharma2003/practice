"""Analyze the 2x2 branch grid in OTHER.md. Data from feedback.py other."""
import numpy as np

def cross(rows):
    assert [(r['who'],r['episode']) for r in rows]==[(j,i) for j in range(2) for i in range(16)]
    draw=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(v):
        assert v.shape==(32,)
        z=v.reshape(2,16).mean(0)
        return [z.mean(),*np.quantile(z[draw].mean(1),[.025,.975])]
    out={}
    for arm in ['clean','keys','restore']:
        def matrix(key):
            # [history, asked color (X or its complement), supplied pet (0 or 1)]
            return np.array([[[cell[key] for cell in r[arm+s]] for s in ['', '_other']] for r in rows],float)
        res=out[arm]={}
        for field in ['p1','pair1','top1']:
            d=matrix(field)
            chosen,other=(d[:,:,1]-d[:,:,0]).T
            res[field]=dict(chosen=interval(chosen),other=interval(other),
                            difference=interval(chosen-other),L=interval((chosen+other)/2),B=interval((chosen-other)/2))
        p1=matrix('p1')
        p0=p1*np.exp(matrix('gap'))
        assert np.all((p0+p1>0)&(p0+p1<=1+1e-10))
        np.testing.assert_allclose(p1/(p0+p1),matrix('pair1'),rtol=0,atol=1e-10)
        excess=np.maximum(np.stack([p0,p1],axis=3).sum(1)-1,0)
        res['candidate_mass']={f'color_offset_{j}_word_{y}':interval((p0+p1)[:,j,y])
                               for j in range(2) for y in range(2)}
        res['average_word_violation']=interval(excess.max(2).mean(1))
        res['violation']={f'given_{y}_pet_{j}':interval(excess[:,y,j]) for y in range(2) for j in range(2)}
        res['max_violation']=interval(excess.max((1,2)))
        res['greedy']={}
        for j,label in enumerate(['chosen','other']):
            v0,v1=matrix('top0')[:,j],matrix('top1')[:,j]
            res['greedy'][label]=dict(repeat=interval(v0[:,0]*v1[:,1]),
                reverse=interval(v1[:,0]*v0[:,1]),any=interval(np.diff(matrix('winner')[:,j],axis=1)[:,0]!=0))
    return out
