"""Prepare randomized blind pairs of generating laws, summaries and clean likelihoods."""
from pathlib import Path
import sys
import numpy as np
from twostories_stats import packet,shuffle,codes
from model import tokenizer

def collect(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(672140)
    for m in 'RH':
        data,x,keys=packet(m)
        idx=codes(shuffle(data,m),Path('review/twostories')/m)
        y=np.load(f'outputs/order/{m}.order.npz')
        assert set(y['special'])==set(tokenizer(m,1).all_special_ids)
        assert np.array_equal(y['own'],x['lp'])
        for k in rng.permutation(np.arange(1,len(keys))):
            j=rng.permutation(2)
            p=dest/f'arm{len(list(dest.glob("arm*.npz"))):02d}.npz'
            v=np.array([idx[line] for line in data[k]['lines']]).reshape(3,384,2)
            np.savez_compressed(p,source=x['lp'][k][...,j],other=y['cross'][0,k-1][...,j],
                                votes=v,ids=x['ids'][k],special=y['special'])
            print(p.name,m,*keys[k])
if __name__=='__main__':collect(Path(sys.argv[1]))
