"""Blind dose check. All dose ratios and the 5% band use the family header target.
Descriptive only. Pearson correlations use 36 means or within-lesson deviations.
A 'movement' is the unsigned mean absolute change in the two supplied test
probabilities, across all test rows. It is neither an outcome score nor full KL.
"""
from pathlib import Path
import csv, gzip, json
import numpy as np

D = Path(__file__).resolve().parent
METRICS = ('cal', 'audit', 'frozen_cal', 'frozen_audit')
W = [[1,1], [1,-1], [-1,1], [-1,-1]]
def off(v):
    return np.abs(v-1) > .05 + 1e-12

def read(family):
    seen = set()
    with gzip.open(D / (family+'.jsonl.gz'), 'rt') as source:
        h = json.loads(next(source))
        t = h['target_kl']
        a, b = h['calibration_and_audit']
        assert len(set(a+b)) == len(a)+len(b)
        assert h['family'] == family and t > 0
        for x in map(json.loads,source):
            seed, lesson = (x['lesson'][s] for s in ('seed','index'))
            assert (seed,lesson) not in seen and x['worlds'] == W
            seen.add((seed,lesson))
            assert set(x['arms']) == {'arm'+str(i) for i in range(1,8)}
            for arm,u in x['arms'].items():
                v = u['frozen']
                doses = np.array([u['kl'],u['audit'],v['kl'],v['audit']]) / t
                path = np.array(u['path'])
                assert doses.shape == (4,4) and path.shape[1:] == (2,4)
                assert np.all(np.isfinite(doses) & (doses>0))
                assert np.all(np.isfinite(path) & (path>0))
                for j,(w1,w2) in enumerate(W):
                    n,k = path[:,:,j].T
                    err = abs(k/t-1)
                    sel = np.flatnonzero((n==u['norm'][j]) & (k==u['kl'][j]))
                    row = dict(family=family,arm=arm,seed=seed,index=lesson,w1=w1,w2=w2,
                        target=t,alpha=u['alpha'][j],norm=u['norm'][j],iterations=len(k),
                        selected_step=int(sel[0]+1) if len(sel) else -1,
                        closest=int(abs(doses[0,j]-1) <= err.min()+1e-12),
                        last_diff=int(k[-1]!=u['kl'][j]),
                        first_hit_2p5=int(np.argmax(err <= .025)+1) if min(err)<=.025 else -1,
                        audit_over_cal=doses[1,j]/doses[0,j])
                    for i,m in enumerate(METRICS):
                        row[m+'_ratio'] = doses[i,j]
                        row[m+'_outside5'] = int(off(doses[i,j]))
                        row[m+'_lesson_ratio'] = doses[i].mean()
                        row[m+'_lesson_outside5'] = int(off(doses[i].mean()))
                    for prefix,z in [('',u),('frozen_',v)]:
                        row[prefix+'movement'] = np.abs(np.array(z['p'][j])-x['base']['p'][0]).mean()
                    yield row
        assert seen == {(s,i) for s in h['seeds'] for i in range(h['count'])}

def corr(x,y):
    return np.corrcoef(x.ravel(),y.ravel())[0,1]
def centered(x):
    return x - x.mean(1,keepdims=True)
def summary(rows):
    def get(m):
        return np.array([r[m] for r in rows]).reshape(-1,4)
    path_bad = (get('selected_step')<1) | (get('closest')==0)
    print(rows[0]['family'],rows[0]['arm'],'path issues, nonfinal KL, no 2.5% hit:',
          path_bad.sum(), get('last_diff').sum(),(get('first_hit_2p5')<0).sum())
    alpha = get('alpha')
    assert np.all(np.isfinite(alpha) & (alpha > 0))
    print('  selected alpha max/min across worlds, lesson min/median/max:',
          np.round(np.quantile(alpha.max(1)/alpha.min(1),[0,.5,1]),3))
    for m in METRICS:
        x = get(m+'_ratio')
        eq = x[:,[0,3]].mean(1)
        ne = x[:,[1,2]].mean(1)
        print(' ',m,'off worlds/lesson-means/lessons with any off:',
              off(x).sum(),off(x.mean(1)).sum(),off(x).any(1).sum(),
              'min,mean,max,mean equal/unequal, #lessons equal>unequal:',
              np.round([x.min(),x.mean(),x.max(),eq.mean(),ne.mean()],4),(eq>ne).sum())
    for p in ('','frozen_'):
        x, y = get(p+'audit_ratio'),get(p+'movement')
        print(' ',p+'audit vs movement r (lesson means, within lesson, within after removing world means)',
              np.round([corr(x.mean(1),y.mean(1)),corr(centered(x),centered(y)),
                        corr(centered(x-x.mean(0)),centered(y-y.mean(0)))],3))

if __name__=='__main__':
    rows=[r for f in 'HR' for r in read(f)]
    with open(D/'doses.csv','w',newline='') as output:
        writer=csv.DictWriter(output,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for f in 'HR':
        family=[r for r in rows if r['family']==f]
        for arm in sorted({r['arm'] for r in family}):
            summary([r for r in family if r['arm']==arm])
        for m in METRICS:
            print(f,m,'off',sum(r[m+'_outside5'] for r in family),
                  'lesson means',sum(r[m+'_lesson_outside5'] for r in family)//4)
