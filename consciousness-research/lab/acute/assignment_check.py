"""Bounded companion estimates and exact recovery of original information summaries."""
from pathlib import Path
import csv,json,sys
import numpy as np
from analyze import write
from order_stats import evidence,statistic
from twostories_stats import pair

def audit(m):
    folder=Path('outputs/order')
    def table(suffix,base=folder):
        with (base/(m+'.'+suffix+'.csv')).open() as f:return list(csv.DictReader(f))
    x=np.load(f'order_inputs/{m}.npz')
    y=np.load(folder/(m+'.order.npz'))
    key=lambda r:(r['group'],int(r['seed']))
    info={key(r):float(r['value']) for r in table('info',Path('outputs/channel')) if r['term']=='t16'}
    orig={key(r):float(r['original']) for r in table('overlap') if r['original']}
    assert len(orig)==len(info)-1==10
    for k,v in orig.items():
        assert abs(info['clean',0]-info[k]-v)<1.e-12
    end=np.isin(x['ids'],y['special'])
    own=evidence(y['own'],end)
    cross=y['cross']
    records=table('order')
    cfg=json.loads(str(x['spec']))
    for j,arm in enumerate(cfg['arms']):
        for reverse in (0,1):
            i=0 if reverse else j+1
            out=records[2*j+reverse]
            assert key(out)==(arm['control'],arm['seed'])
            assert out['direction']==('reverse' if reverse else 'forward')
            a=own[i]
            b=evidence(cross[reverse,j],end[i])
            u,v=pair(a,a,np.ones_like(a,bool))
            _,w=pair(a,b,np.ones_like(a,bool))
            np.testing.assert_allclose((v.mean()-w.mean())/2,float(out['regret']),atol=1.e-12)
            assert abs(.5*(1+v.mean())-float(out['optimal']))<1.e-12
            # Condition on opposite roles directly in the sampled triplet. No clipping.
            norm=u.sum()
            assert norm>0
            yield dict(group=key(out)[0],seed=key(out)[1],direction=out['direction'],
                opposite_mass=u.mean()/2,optimal=(1+v.sum()/norm)/2,other=(1+w.sum()/norm)/2,
                regret=(v-w).sum()/(2*norm),first_regret=float(out['first_regret']),
                original_optimal=float(out['optimal']),original_other=float(out['other']))

if __name__=='__main__':
    for m in sys.argv[1:]:
        records=list(audit(m))
        write(records,Path('outputs/order')/(m+'.bounded.csv'))
        print(m,records[0])
