"""Posterior redraw for an unweighted count on each fixed pair of simulator seeds."""
import sys
import numpy as np
from pathlib import Path
from tokenizers import Tokenizer
from twostories_stats import packet,shuffle,codes,evidence,tokenizer,write,pair
from review.paired.role_text import features
from model import root

def table(m):
    data,x,keys=packet(m)
    labels=codes(shuffle(data,m),Path('review/twostories')/m)
    y=np.load(f'outputs/order/{m}.order.npz')
    ids=x['ids']
    assert np.array_equal(y['own'],x['lp'])
    tok=Tokenizer.from_file(str(root/(m+'1')/'tokenizer.json'))
    end=np.isin(ids,tokenizer(m,1).all_special_ids)
    own=evidence(x['lp'],end)
    other=np.concatenate([own[:1],evidence(y['cross'][0],end[1:])],0)
    role=np.random.default_rng(862734).random((11,3,384))<np.exp(-np.logaddexp(0.,-own))
    for k,(group,seed) in enumerate(keys):
        h=np.asarray([labels[line]==('H','H') for line in data[k]['lines']]).reshape(3,384)
        _,filters,_=features(tok,ids[k])
        for f in ['clean','no_denial']:assert not (filters[f]&end[k].any(2)).any()
        for name,ok in [('any',h),('clean',h&filters['clean']),('no_denial',h&filters['no_denial'])]:
            for same in (False,True):
                for decoder,score in [('clean',other[k]),('optimal',own[k])]:
                    u,v=pair(own[k],score,ok,ids[k,:,:,0] if same else None)
                    for i,j in [(0,1),(0,2),(1,2)]:
                        opposite=role[k,i]!=role[k,j]
                        chosen=opposite&ok[i]&ok[j]
                        if same:chosen&=ids[k,i,:,0]==ids[k,j,:,0]
                        signed=(score[i]-score[j])*np.where(role[k,i],1,-1)
                        right=int((chosen&(signed>0)).sum())
                        ties=int((chosen&(signed==0)).sum())
                        n=int(chosen.sum())
                        yield dict(group=group,seed=seed,decoder=decoder,filter=name,same=same,i=i,j=j,
                            opposite=int(opposite.sum()),n=n,correct=right,ties=ties,
                            rate=(right+ties/2)/n if n else None,weighted_event=u.mean(),
                            weighted_rate=.5*(1+v.sum()/u.sum()) if u.sum() else None)

if __name__=='__main__':
    for m in sys.argv[1:]:
        rows=list(table(m))
        write(rows,Path('outputs/order')/(m+'.count.csv'))
        for r in rows:
            if r['decoder']=='clean' and r['group']=='lag_1' and r['i']==0 and r['j']==1:
                print(m,r['filter'],r['same'],r['n'],r['correct'],r['ties'],r['weighted_rate'])
