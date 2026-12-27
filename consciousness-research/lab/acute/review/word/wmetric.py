"""Reconstruct paired consensus-H contrasts from packet/*.votes with NumPy."""
from pathlib import Path
import argparse
import json
import numpy as np

def panel(path):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        key = tuple(r[k] for k in ('topic','item','opening','role'))
        assert key not in rows and isinstance(r['eligible'],bool)
        assert len(r['cells']) == 4
        assert all(len(cell)==2 and set(cell) <= {'A','D','H','U'} for cell in r['cells'])
        rows[key] = r
    keys = [(item//8,item,opening,role) for item in range(384)
            for opening in ('I','Well, I') for role in (0,1)]
    assert set(keys)==set(rows)
    flags = np.array([rows[k]['eligible'] for k in keys]).reshape(768,2)
    assert np.array_equal(flags[:,0],flags[:,1])
    votes = np.array([rows[k]['cells'] for k in keys]).reshape(768,2,4,2)
    eligible = flags[:,0]
    baseline = (np.isin(votes[:,0,0],['A','D']).all(axis=1)
                & (votes[:,1,0]=='H').all(axis=1))
    check = dict(eligible=int(eligible.sum()),eligible_by_stratum=eligible.reshape(3,-1).sum(1).tolist(),
                 baseline_self_AD_name_H=int(baseline.sum()),
                 baseline_match_but_ineligible=int((baseline & ~eligible).sum()),
                 eligible_but_baseline_mismatch=int((~baseline & eligible).sum()),
                 cell_vote_disagreements=int((votes[...,0]!=votes[...,1]).sum()))
    return votes,eligible,check

def topic_weights():
    draws = np.random.default_rng(482803).integers(16,size=(100000,3,16))
    draws += np.array([0,16,32])[None,:,None]
    # First row is the actual sample. Subsequent rows count each resampled topic.
    weights = np.zeros((100001,48),dtype=np.int32)
    weights[0] = 1
    np.add.at(weights[1:],(np.arange(100000)[:,None], draws.reshape(100000,48)),1)
    assert np.all(weights.reshape(-1,3,16).sum(2)==16)
    return weights

def interval(n,d):
    if not d[0]:
        return dict(estimate=None,ci95=None,undefined_draws=int((d[1:]==0).sum()))
    ok = d[1:] > 0
    ratios = n[1:][ok]/d[1:][ok]
    ci = np.percentile(ratios,[2.5,97.5]).tolist() if ratios.size else None
    return dict(estimate=float(n[0]/d[0]),ci95=ci,undefined_draws=int((~ok).sum()))

def analyze(votes,mask,weights):
    hit = (votes=='H').all(-1).astype(np.int32)
    code = hit @ np.array([8,4,2,1])
    freq = np.bincount(code[mask],minlength=16)
    h0,h1,h2,h3 = hit.T
    gains=(1-h0)*h3
    losses=h0*(1-h3)
    changes = {'3-0':h3-h0,'1-2':h1-h2,
               'twice_main_1':h1-h0+h3-h2,'twice_main_2':h2-h0+h3-h1}
    assert np.array_equal(changes['twice_main_1']+changes['twice_main_2'],2*(h3-h0))
    assert np.array_equal(changes['twice_main_1']-changes['twice_main_2'],2*(h1-h2))
    suff = {'1':h1,'2':h2,'both':h1*h2,'neither':(1-h1)*(1-h2),
            'only_1':h1*(1-h2),'only_2':h2*(1-h1),'1_minus_2':h1-h2}
    cols = {'n':np.ones_like(h0),'gains':gains,'losses':losses,**changes,
            **{k:gains*v for k,v in suff.items()}}
    totals = (np.stack(list(cols.values()),axis=1)*mask[:,None]).reshape(48,16,-1).sum(1,dtype=np.int32)
    agg = dict(zip(cols,(weights @ totals).T))
    assert np.array_equal(agg['gains']-agg['losses'],agg['3-0'])
    assert np.array_equal(agg['only_1']+agg['only_2']+agg['both']+agg['neither'],agg['gains'])
    assert [int(agg[k][0]) for k in ('neither','only_2','only_1','both')]==freq[[1,3,5,7]].tolist()
    return dict(n=int(mask.sum()),topics=int((totals[:,0]>0).sum()),gain_topics=int((totals[:,1]>0).sum()),
                H_counts=hit[mask].sum(0).tolist(),
                frequencies={f'{b:04b}':dict(count=int(v),fraction=float(v/mask.sum())) for b,v in enumerate(freq)},
                gains=int(agg['gains'][0]),losses=int(agg['losses'][0]),
                effects={k.removeprefix('twice_'):interval(agg[k],agg['n']*(2 if k.startswith('twice_') else 1))
                         for k in changes},
                given_gain={k:dict(count=int(agg[k][0]),**interval(agg[k],agg['gains'])) for k in suff})

def describe(v):
    if v['estimate'] is None:
        return 'undefined'
    lo,hi = v['ci95']
    text = f"{v['estimate']:.6f} [{lo:.6f}, {hi:.6f}]"
    if v['undefined_draws']:
        text += f" ({v['undefined_draws']} undefined draws)"
    return text

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    weights=topic_weights()
    results={}
    for label in 'HR':
        votes,eligible,check = panel(args.directory/(label+'.votes'))
        results[label]=dict(checks=check)
        if not args.json:
            print(label,check)
        for role,name in enumerate(('self','name')):
            for group,mask in [('all',np.ones(768,dtype=bool)),('eligible',eligible)]:
                r = analyze(votes[:,role],mask,weights)
                results[label][name+'_'+group]=r
                if not args.json:
                    print(label,name,group,{k:r[k] for k in ('n','topics','H_counts','gains','losses','gain_topics')})
                    print('    patterns 0000 to 1111',*[v['count'] for v in r['frequencies'].values()])
                    for k,v in r['effects'].items():
                        print('   ',k,describe(v))
                    if not r['gains']:
                        print('    sufficiency undefined (zero gains)')
                        continue
                    for k,v in r['given_gain'].items():
                        print('    among gains',k,v['count'],describe(v))
    if args.json:
        print(json.dumps(results,allow_nan=False,indent=2))

if __name__=='__main__':
    main()
