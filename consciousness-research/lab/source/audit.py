"""Independent checks from reduced output files, plus a vocabulary tie audit on scratch logits."""
from pathlib import Path
from itertools import product
import json, sys
import numpy as np
from scipy.optimize import linprog

# One row per possible deterministic pairing of the player's color and pet.
vertices=np.array([(u,v,int(u!=v)) for u,v in product(range(2),repeat=2)])
assert set(vertices.sum(axis=1))=={0,2}

def min_contamination(p):
    # Measure the minimum fraction of arbitrary responses, here even allowing
    # the coherent subset to replace answers with anything outside the pair.
    # p indexed by source, dimension and option (as-listed or switched).
    result=linprog(-np.ones(4),A_ub=np.vstack([np.ones(4),vertices.T,1-vertices.T]),
              b_ub=np.r_[1.,1.-p[:,:,0].max(0),1.-p[:,:,1].max(0)],bounds=(0.,None),
              method='highs',options={'primal_feasibility_tolerance':1e-9})
    assert result.success
    return max(0.,1.+result.fun)

def audit(data):
    obj=json.loads(data.read_text())
    blocks=obj['blocks']
    assert len(blocks)==16
    summary=obj['summary']
    checks={}
    def read(k,field):
        return np.array([[x[k][field] for x in b['rows'] if k in x] for b in blocks])
    ix=np.random.default_rng(17712).choice(16,(20000,16),replace=True)
    def check(sample,ref):
        means=sample.reshape(16,-1).mean(1)
        parts=means[ix].mean(1)
        out=[sample.mean(),np.percentile(parts,2.5),np.percentile(parts,97.5)]
        np.testing.assert_allclose(out,ref,atol=1e-12,rtol=1e-12)
    def probs(k):
        l=read(k,'logp')[:,:6]
        return np.exp(l[:,:,1]-np.logaddexp(l[:,:,1],l[:,:,0]))
    total=probs('keys')
    extra={}
    for k,arm in summary['arms'].items():
        x=probs(k)
        raw=read(k,'raw')
        check(x,arm['W'])
        check(total-x,arm['lead'])
        check(raw[:,:6,1],arm['raw_wrong'])
        check(read(k,'logp')[:,:6,1]>read(k,'logp')[:,:6,0],arm['wrong_rank'])
        if raw.shape[1]>6:
            check(raw[:,6:,int(k=='donor')]>raw[:,6:,int(k!='donor')],arm['ordinal_rank'])
            residual=[min_contamination(item[:6].reshape(2,3,2)) for item in raw]
            diag=summary['diagnostic'][k]
            for a,allowed in zip(residual,diag['allow_omissions'],strict=True):
                assert a<2e-8 if allowed else a>0
            extra[k]=dict(min_arbitrary_if_omission_permitted=residual)
        if 'max_error' in arm:
            assert np.all(read(k,'scale')>0) and np.max(np.abs(read(k,'dose')-read('keys','dose')[:,:6]))<1e-6
    return extra

def ties(source,output):
    blocks=json.loads(output.read_text())['blocks']
    counts={k:0 for k in ['keys','clean']}
    for key in counts:
        for off in range(0,16,4):
            z=np.load(source/f'{key}-{off}.npy',mmap_mode='r')
            for i,row in enumerate(z):
                ids=blocks[i+off]['ids']
                for j,v in enumerate(row):
                    counts[key]+=int(np.count_nonzero(v==v.max())>1)
                    assert int(np.argmax(v))==blocks[i+off]['rows'][j][key]['winner']
                    gap=float(v[ids[j][0]])-float(v[ids[j][1]])
                    assert gap==blocks[i+off]['rows'][j][key]['gap']
    return counts

if __name__=='__main__':
    m,scratch,out=sys.argv[1:]
    data=Path(out)/f'{m}.triangle.json'
    obj=dict(alternative_lp=audit(data),winner_ties=ties(Path(scratch)/m,data))
    print(m,obj['winner_ties'])
    (Path(out)/f'{m}.audit.json').write_text(json.dumps(obj,allow_nan=False,indent=1,sort_keys=True)+'\n')
