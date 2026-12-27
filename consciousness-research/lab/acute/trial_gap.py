"""At which steps do prefill-plus-batched and incremental token scores diverge?"""
import sys,gzip,json
from pathlib import Path
import numpy as np
from relay import tokenizer,controls

def stream(m,seed,folder=None):
    if folder:f=(Path(folder)/f'{m}.triad.txt').open()
    else:f=gzip.open(f'outputs/triad/{m}.{seed}.triad.txt.gz','rt')
    with f:
        s=json.loads(next(f))['spec']
        for line in f:
            r=json.loads(line)
            if 'arm' not in r:continue
            if r['arm'] is not None and r['arm']!=s['arms'][0]:continue
            for j,x in enumerate(r['trials']):
                k=s['score']
                ids=np.array(x['ids'])[:,:k]
                lp=np.array(x['lp'])
                exact=np.array(x['trace'])[:,:k,2]
                yield r['offset'],int(r['arm'] is not None),j,ids,lp,exact

def report(m,seeds):
    t=tokenizer(m,1)
    extra=list(controls(t))
    for seed in seeds:
        q=[v for v in stream(m,seed) if v[1]==0]
        ids=np.concatenate([v[3] for v in q])
        ref=np.concatenate([v[5] for v in q])
        batched=np.concatenate([v[4] for v in q])[:,np.arange(3),np.arange(3)].reshape(ref.shape)
        g=abs(ref-batched)
        assert not g[:,0].any() and g.shape==(2304,12)
        visible=~np.maximum.accumulate(np.isin(ids,extra),1)
        def show(key,x):
            print(m,seed,key,x.size,'mean',round(x.mean(),6),'p50,p95,p99,max',np.quantile(x,[.5,.95,.99,1]).round(6),
                  '>.1',sum(x>.1),'>1',sum(x>1))
        show('all',g.ravel())
        show('before stop',g[visible])
        show('abs total',abs((ref-batched).sum(1)))
        print('max by token',g.max(0).round(4))
if __name__=='__main__':
    for m in 'HR':report(m,sys.argv[1:] or (80231,80232,80233))
