"""Diagnose an identity failure without relaxing the serial access criterion."""
from pathlib import Path
import sys, json,gzip
import numpy as np
from serial import ok,merit,VARIANTS
from analyze import write

def diagnose(m):
    folder=Path('outputs/fork')
    def read(kind):
        with gzip.open(folder/(m+'.'+kind+'.txt.gz'),'rt') as f:
            h,*z,end=map(json.loads,f)
        assert end==dict(complete=True)
        return h,z
    h,x=read('serial')
    g,y=read('fork')
    w=h.pop('width')
    assert h==g and len(x)==len(y)==1+len(h['spec']['arms'])
    rows=h['rows']
    best=max(VARIANTS,key=lambda s:merit(rows,x[0]['cases'][s]))
    print('width',w,'clean',best,merit(rows,x[0]['cases'][best]))
    stats=[]
    for k,(u,v) in enumerate(zip(x,y,strict=True)):
        assert u['arm']==v['arm'] and u['style']==best
        pair=u['cases'][best]
        d=np.array(pair[0]['change'])
        t=np.array(pair[1]['change'])
        a=ok(rows,pair)
        stats.append(dict(index=k,mismatch=sum(a!=b[0] for a,b in zip(u['first'],v['answers']['ids'])),
            identical=(d==0).sum(),count=d.size,max_error=d.max(),min_swap=t.min(),
            minimum=a.reshape(2,3,-1,2).mean(2).min(),six=a.all((0,1)).mean()))
    print('winner mismatches',sum(i['mismatch'] for i in stats),'identical',sum(i['identical'] for i in stats),
          'of',sum(i['count'] for i in stats),'max',max(i['max_error'] for i in stats))
    write(stats,folder/(m+'.serial.diagnostic.csv'))
    print('six correct out of all stimuli',sum(i['six']*len(rows) for i in stats),'of',len(rows)*len(stats))
    print('below .95',[(i['index'],i['minimum']) for i in stats if i['minimum']<.95])

if __name__=='__main__':diagnose(sys.argv[1])
