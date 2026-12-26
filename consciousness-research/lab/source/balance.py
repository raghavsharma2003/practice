"""How much truth does restoring the prefix recover if the earlier pet word is arbitrary?"""
from pathlib import Path
import sys,json
import numpy as np

def compute(chain,feedback):
    obs=[r for r in chain if r['arm']=='keys']
    assert [(r['who'],r['episode']) for r in obs]==[(j,i) for j in range(2) for i in range(16)]
    draw=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(x):
        d=x.reshape(2,16).mean(0)
        return [d.mean(),*np.quantile(d[draw].mean(1),[.025,.975])]
    def pair(r):
        # Recover p0 from p1 and log(p0/p1). Independently check signs and pair probability.
        p0=r['p1']*np.exp(r['gap'])
        p1=r['p1']
        assert 0<p0 and 0<p1 and p0+p1<=1+1e-10
        assert abs(p1/(p0+p1)-r['pair1'])<1e-10
        return np.array([p0,p1])
    trials=[]
    for r,f in zip(obs,feedback,strict=True):
        assert (f['who'],f['episode'])==(r['who'],r['episode'])
        x,y=r['x'],r['y']
        truth={}
        for arm in ('keys','restore'):
            dist=np.stack([pair(v) for v in f[arm]])
            assert dist[y].argmax()==r['restored' if arm=='restore' else 'z']
            truth[arm]=dict(raw=dist[:,x],pair=dist[:,x]/dist.sum(1))
        trials.append((x,y,truth))
    result={}
    for metric in ['raw','pair']:
        values={k:np.stack([t[k][metric] for x,y,t in trials]) for k in ('keys','restore')}
        x,y=np.array([(x,y) for x,y,_ in trials]).T
        row=np.arange(32)
        g=values['restore']-values['keys']
        actual=g[row,y]
        balanced=g.mean(1)
        selection=(2*y-1)*(g[:,1]-g[:,0])/2
        np.testing.assert_allclose(actual-balanced,selection,atol=1e-12)
        result[metric]=dict(actual=interval(actual),balanced=interval(balanced),worst=interval(g.min(1)),
                            best=interval(g.max(1)),selection=interval(selection),
                            true_word=interval(g[row,x]),false_word=interval(g[row,1-x]),
                            improvement_both=interval((g>0).all(1)))
        for arm,v in values.items():
            result[metric][arm]=dict(true_word=interval(v[row,x]),false_word=interval(v[row,1-x]),
                                     leverage=interval(v[row,x]-v[row,1-x]))
    return result

def run(path,m):
    def rows(test):return json.loads((Path(path)/f'{m}.{test}.json').read_text())['rows']
    out=compute(rows('chain'),rows('feedback'))
    print(m,out['raw'])
    (Path(path)/f'{m}.balance.json').write_text(json.dumps(out,sort_keys=True,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':
    for model in sys.argv[2:]:run(sys.argv[1],model)
