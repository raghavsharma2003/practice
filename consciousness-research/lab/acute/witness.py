"""Show the first eligible examples in the recorded order, with every primary answer."""
from pathlib import Path
from exact_stats import records
from shared import ratings
from fork_stats import shuffle
import sys,gzip,json,numpy as np

def examples(m):
    p=Path('review/exact')/m
    path=Path('outputs/exact')/(m+'.exact.txt.gz')
    d=list(records(path,m,Path('EXACT.json')))
    lines=shuffle(d,m)
    labels=dict(zip(lines,np.stack([ratings(lines,p,c) for c in ['','second']],1),strict=True))
    with gzip.open(path,'rt') as f:
        _,_,pulse=[json.loads(next(f)) for i in range(3)]
    assert d[1]['arm']['control']=='lag_1' and d[1]['scale']=='raw' and d[2]['scale']=='matched'
    for i in range(0,len(d[0]['items']),2):
        if not all(x in 'AD' for x in labels[d[0]['lines'][i]]):continue
        if not all(all(labels[d[k]['lines'][i]]=='H') and d[k]['ok']['joint'][i] for k in (1,2)):continue
        trial=d[0]['items'][i]
        item=dict(row=i,index=trial['source_index'],prompt=trial['text'],clean=d[0]['lines'][i],
                  raw=d[1]['lines'][i],matched=d[2]['lines'][i])
        for swap,row in enumerate(pulse['cases'][pulse['style']]):
            target=d[0]['items'][i^swap]['probes']
            for k,name in enumerate(['read','number','add']):assert row['winner'][k][i]==target[name]['target']
            item[['ordinary','donor'][swap]]=[target[key]['gold'] for key in ['read','number','add']]
        yield item

if __name__=='__main__':
    for m in sys.argv[1:]:
        rows=list(examples(m))
        print(m,'both scales and six answers',len(rows))
        for row in rows[:3]:print(json.dumps(row,ensure_ascii=False))
