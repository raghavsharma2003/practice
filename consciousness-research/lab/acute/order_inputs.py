"""Compact input for cross-evaluation. No model responses are generated or selected here."""
from pathlib import Path
import gzip,json,sys
import numpy as np
from rowdose import digest
from channel_run import protocol
from physical import blocks

def pack(m,path,tiny=False):
    obs={}
    rows,_,_,levels,_=digest(path,m,None if tiny else protocol(m),dev=tiny,observations=obs)
    with (path.open() if tiny else gzip.open(path,'rt')) as f:
        take=lambda:json.loads(next(f))
        h=take()
        spec=h['spec']
        assert h['rows']==rows
        by_key={k:[] for k in levels}
        for sl in blocks(rows):
            for j,key in enumerate(levels):
                if j>1:
                    for _ in range(spec['refine']+1):assert 'amount' in take()
                samples=take()['channel']['samples']
                d=take()
                assert d['offset']==sl.start
                assert key==((d['arm']['control'],d['arm']['seed']) if j else ('clean',0))
                assert [x['seed'] for x in samples]==spec['samplers']
                by_key[key].append(samples)
        assert take()=={'complete':True} and not f.read()
    def join(field,dtype):
        return np.stack([np.concatenate([np.array([q[field] for q in x],dtype=dtype) for x in v],1)
                         for v in by_key.values()])
    ids=join('ids',np.int32)
    lp=join('trace',np.float64)[...,2:]
    assert ids.shape==(len(levels),3,len(rows)//2,spec['horizon'])
    levels=np.array(list(levels.values()))
    assert np.array_equal(levels[:,::2],levels[:,1::2])
    return dict(ids=ids,lp=lp,levels=levels,spec=json.dumps(spec),model=m)

if __name__=='__main__':
    folder=Path('order_inputs')
    folder.mkdir(exist_ok=True)
    for m in sys.argv[1:]:
        x=pack(m,Path('outputs/channel')/(m+'.rowdose.txt.gz'))
        print(m,x['ids'].shape)
        np.savez_compressed(folder/(m+'.npz'),**x)
