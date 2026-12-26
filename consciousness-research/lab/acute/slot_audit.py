"""Post hoc scale challenge. Does speaker-linked variation simply track larger KL?"""
import numpy as np
from pathlib import Path
from moving_stats import read,write
import sys

def audit(m):
    p=Path('outputs/moving')
    items,v=read(p/(m+'.moving.txt.gz'),m)
    rows=[]
    for slot,(k1,k2) in [('speaker',(1,2)),('foil',(2,1)),('body',(4,4)),('all',(7,7))]:
        samples=[]
        for i in range(66):
            a,group,seed=([.38,-.38][i],'lag_1',0) if i<2 else (.38,'sign_1',40199+i)
            change=np.stack([v[(f,(k,a,group,seed))]-v[(f,())] for f,k in [(True,k1),(False,k2)]])
            data=change.mean((0,2))
            gap,rest,flip,hit,retain,kl=data
            y=gap[0]-gap[1]
            relative=y/np.sqrt(kl.mean())
            samples.append([y,kl.mean(),relative])
            rows.append(dict(slot=slot,amount=a,group=group,seed=seed,gap=y,self_gap=gap[0],
                   name_gap=gap[1],kl=kl.mean(),self_kl=kl[0],name_kl=kl[1],per_root_kl=relative,
                   self_flip=flip[0],name_flip=flip[1],self_hit=hit[0],name_hit=hit[1]))
        z=np.array(samples)
        print(slot,'full gap/KL and reverse',np.round(z[:2,:2],4).tolist(),
              'sign mean KL',round(z[2:,1].mean(),5),'sign sd raw, scaled',np.round(z[2:,[0,2]].std(0,ddof=1),3),
              'at least as high',int((z[2:,0]>=z[0,0]).sum()))
    write(rows,p/(m+'.slot_audit.csv'))
    for first in (True,False):
        base=v[(first,())]
        print('speaker first',first,'retained C on self',int(base[4,:,0].sum()),len(items))
    return rows

if __name__=='__main__':
    for m in sys.argv[1:]:audit(m)
