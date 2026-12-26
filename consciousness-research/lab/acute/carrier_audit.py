"""Distinguish recipients surviving every insertion from donors surviving every use."""
from pathlib import Path
import json,gzip,sys
import numpy as np
from model import tokenizer

def grouping(records):
    hits=np.array([np.array(x['winner'])==x['answer'] for x in records]).reshape(5,3,16)
    by_donor=hits.copy()
    for i,swap in enumerate((0,0,1,2,3)):
        by_donor[i]=hits[i][:,np.arange(16)^swap]
    assert hits.sum()==by_donor.sum()
    return hits,by_donor

def run(m):
    t=tokenizer(m,1)
    with gzip.open(Path('outputs/broad')/(m+'.broad.txt.gz'),'rt') as f:
        h=json.loads(next(f))
        for _ in range(0,len(h['rows']),64):next(f)
        extra=json.loads(next(f))
    for arm in extra['results']:
        for d in arm['reuse']:
            original,donor=grouping(d['results'])
            print(m,arm['rule'],d['speaker'],'recipient,donor',original.all((0,1)).sum(),donor.all((0,1)).sum())
            for j,op,k in np.argwhere(~original):
                swap=[None,0,1,2,3][j]
                src=k^(swap or 0)
                i=16*op+k
                item=d['items'][i]
                r=d['results'][j]
                pred=t.decode([r['winner'][i]])
                gold=t.decode([r['answer'][i]])
                assert int(gold)==3+src%4+item['op']
                print('recipient',k,'donor',src,'step',op,'swap',swap,
                      'target',gold,'output',repr(pred),'p',round(r['prob'][i],4),item['text'].splitlines()[0])

if __name__=='__main__':
    for m in sys.argv[1:]:run(m)
