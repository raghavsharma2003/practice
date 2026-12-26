"""Pair a new fresh worker with the original raw run, before applying any reader decisions."""
import gzip,json,hashlib,sys
from pathlib import Path
from collections import Counter
import numpy as np

def read(path):
    with gzip.open(path,'rb') as f: return f.read()

def check(m,original,replay):
    first,second=map(read,[original,replay])
    hashes=[hashlib.sha256(data).hexdigest() for data in (first,second)]
    print(m,*hashes)
    records=[list(map(json.loads,data.splitlines())) for data in (first,second)]
    a,b=records
    assert a[0]==b[0] and a[-1]==b[-1]==dict(complete=True)
    assert a[0]['model']==m
    n=0
    digest=Counter()
    maxdiff=0.
    for x,y in zip(a[1:-1],b[1:-1],strict=True):
        if 'results' in x:
            digest['ability_stream_changes']+=int(x!=y)
            continue
        assert x['offset']==y['offset']
        if 'base' in x:
            keys=['base']
        else:
            assert x['arm']==y['arm']
            assert x['audit']['maximum']==y['audit']['maximum']==[0,0]
            keys=['raw'] if not x['arm'] else ['raw','matched']
            for c,d in zip(x['chain'],y['chain'],strict=True):
                u,v=np.array(c['winner']),np.array(d['winner'])
                digest['blanks']+=u.size
                digest['blank_changes']+=int((u!=v).sum())
        for k in keys:
            u,v=x[k],y[k]
            first_id,second_id=np.array(u['ids']),np.array(v['ids'])
            assert first_id.shape==second_id.shape and first_id.shape[1]==40
            n+=len(first_id)
            digest['id_stream_changes']+=int((first_id!=second_id).any(1).sum())
            digest['line_changes']+=sum(i!=j for i,j in zip(u['text'],v['text'],strict=True))
            if k!='base':
                for field in ['kl','gain','h2']:
                    maxdiff=max(maxdiff,abs(np.array(u['stats'][field])-np.array(v['stats'][field])).max())
    assert n==11520 and digest['blanks']==34560
    print('streams',n,'max numeric change',maxdiff,'counts',dict(digest))
    print('exact replay',first==second)
    return first==second

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Enable assertions')
    p=Path('outputs/broad')
    for m in sys.argv[1:]:
        orig=p/(m+'.broad.txt.gz')
        dest=Path('outputs/broad_replay')/orig.name
        if not check(m,orig,dest):sys.exit(1)
