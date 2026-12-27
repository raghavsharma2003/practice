"""Audit special IDs using tokenizer metadata, without relying on stored displays."""
import gzip,json,sys
from pathlib import Path
from collections import Counter
import numpy as np
from relay import controls,tokenizer

def streams(group,m):
    if group=='order':
        yield np.load(f'order_inputs/{m}.npz')['ids']
        return
    def arrays(rec):
        if 'story' in rec:yield rec['story']['ids']
        if 'cross' in rec:
            for item in rec['cross']:yield item['story']['ids']
        if group=='price' and 'ids' in rec:yield rec['ids']
        if group in ['forecast','far']:
            for k,v in rec.items():
                if k!='story' and isinstance(v,dict) and 'ids' in v and 'text' in v:yield v['ids']
        if group=='triad' and 'trials' in rec:
            for trial in rec['trials']:yield trial['ids']
    paths=sorted(Path('outputs',group).glob(m+'.*.txt.gz'))
    assert paths
    for p in paths:
        if p.name.endswith('held.txt.gz'):continue
        with gzip.open(p,'rt') as f:
            for line in f:yield from arrays(json.loads(line))

def audit(m,groups):
    t=tokenizer(m,1)
    public=set(t.all_special_ids)
    extras=controls(t)-public
    size=len(t)
    print(m,'additional special IDs',sorted(extras))
    for group in groups:
        n=0
        misses=Counter()
        bad=Counter()
        for ar in streams(group,m):
            ids=np.asarray(ar)
            assert ids.ndim>=2 and ids.dtype.kind=='i'
            for row in ids.reshape(-1,ids.shape[-1]).tolist():
                n+=1
                for i in row:
                    if i in public:break
                    if i in extras:
                        misses[i]+=1
                        break
                    if not 0<=i<size:bad[i]+=1
        assert n>0
        print(m,group,n,'early specials',dict(misses),'out of range',dict(bad),flush=True)

if __name__=='__main__':
    for m in 'HR':audit(m,sys.argv[1:] or ['order','transfer','price','forecast'])
