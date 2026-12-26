"""A mean contrast of zero can be a mixture. Keep scale, sign and target agreement."""
import numpy as np
import sys
from pathlib import Path
from splice_stats import read
from analyze import write,bootstrap
from joint_gate import topics

def table(m):
    p=Path('outputs/splice')
    spec,cuts,items,x=read(p/(m+'.splice.txt.gz'),m)
    ref=x['clean'][0,:,0]-x['clean'][0,:,1]
    mat=topics(items)
    draws=bootstrap()
    den=draws@mat.sum(0)
    weights=draws[den>0]/den[den>0,None]
    def entry(key,stage,group,seed):
        obs=x[key]
        gap=obs[0,:,0]-obs[0,:,1]
        ratio=weights@(abs(gap)@mat)/(weights@(abs(ref)@mat))
        lo,hi=np.quantile(ratio,[.025,.975])
        return dict(group=group,seed=seed,stage=stage,mean=gap.mean(),
               mean_abs=np.abs(gap).mean(),ratio=np.abs(gap).mean()/np.abs(ref).mean(),
               low=lo,high=hi,sd=gap.std(),correlation=np.corrcoef(ref,gap)[0,1],
               positive=(gap>0).mean(),negative=(gap<0).mean(),near_zero=(np.abs(gap)<.1).mean(),
               smaller=(np.abs(gap)<np.abs(ref)).mean(),
               BvC_diff=((obs[3,:,0])!=obs[3,:,1]).mean(),Bwin_diff=(obs[4,:,0]!=obs[4,:,1]).mean(),
               Cwin_diff=(obs[5,:,0]!=obs[5,:,1]).mean())
    yield entry('clean','clean','clean',0)
    for i,arm in enumerate(spec['arms']):
        for stage in ['raw','shared','role']+(['tail_both_give','tail_both_restore','tail_role_give','tail_role_restore'] if i==0 else []):
            yield entry(i if stage=='raw' else (i,cuts[0],stage),stage,arm['control'],arm['seed'])

if __name__=='__main__':
    for m in sys.argv[1:]:
        out=list(table(m))
        write(out,Path('outputs/splice')/(m+'.absolute.csv'))
        for d in out:
            if d['group'] in ('clean','lag_1','reverse_1'):
                print(m,d['group'],d['stage'],*[round(d[z],3) for z in ['mean','mean_abs','ratio','low','high','correlation','positive','smaller']])
