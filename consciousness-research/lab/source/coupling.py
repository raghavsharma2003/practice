"""Raw marginal Fréchet bounds for each person and each episode."""
from pathlib import Path
import sys,json
import numpy as np
from itertools import product
from scipy.optimize import linprog

def certify(p):
    # Independent finite LP over the six event indicators.
    worlds=np.array(list(product([0.,1.],repeat=6)))
    lhs=np.vstack([np.ones(len(worlds)),worlds.T])
    selfevent=worlds[:,[0,1,5]].min(1)
    partner=worlds[:,[3,4,2]].min(1)
    targets=[selfevent,partner,np.maximum(selfevent,partner),selfevent*partner]
    def solve(obj):
        z=linprog(obj,A_eq=lhs,b_eq=np.r_[1.,p],bounds=(0,None),method='highs',
                  options=dict(primal_feasibility_tolerance=1e-9))
        assert z.success
        return z.fun
    return [solve(c) for c in targets]

def compute(m,path):
    rows=json.loads((Path(path)/f'{m}.triangle.json').read_text())['blocks']
    ix=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(v):return [v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])]
    out={}
    for k in rows[0]['rows'][0]:
        p=np.array([[r[k]['raw'][1] for r in a['rows'][:6]] for a in rows])
        a=p[:,[0,1,5]].mean(1)
        b=p[:,[3,4,2]].mean(1)
        l,r=[np.maximum(0,3*v-2) for v in [a,b]]
        vals=np.column_stack([l,r,np.maximum(l,r),np.maximum(0,l+r-1)])
        if k in ('clean','donor','joint','keys','values'):
            np.testing.assert_allclose([certify(v) for v in p],vals,atol=1e-7,rtol=0)
        out[k]=dict(self_mean=interval(a),partner_mean=interval(b),
              lower={s:interval(v) for s,v in zip(['self','partner','either','both'],vals.T)},
              by_episode=vals.tolist())
    print(m,out['keys']['lower'])
    (Path(path)/f'{m}.coupling.json').write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')

if __name__=='__main__':
    for m in 'gq':compute(m,sys.argv[1])
