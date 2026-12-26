"""Compare contents, before asking if fresh masked coders agree with the old ones."""
from pathlib import Path
import gzip,json,sys
import numpy as np
from physical_stats import shuffle,masked,ratings

def read(path):
    with gzip.open(path,'rt') as f:
        h=json.loads(next(f))
        ref=h['spec']['arms'][0]
        records={}
        for line in f:
            d=json.loads(line)
            if 'chain' not in d:continue
            arm=d['arm']
            k=('clean',0) if arm is None else (arm['control'],arm['seed'])
            z=records.setdefault(k,[])
            assert d['offset']==len(z)
            if k[0]=='lag_1':assert arm==ref
            n=len(d['story']['ids'])
            for i in range(n):
                z.append(dict(ids=d['story']['ids'][i],text=d['story']['text'][i],
                    kl=d['kl'][i],winners=[c['winner'][j][i] for c in d['chain'] for j in range(3)]))
        assert d==dict(complete=True) and all(len(x)==len(h['rows']) for x in records.values())
        return h['rows'],ref,records

def compare(m,with_labels=False):
    prev='late' if m=='R' else 'physical'
    def load(s,tail):
        rows,ref,data=read(Path('outputs')/s/(m+'.'+tail+'.txt.gz'))
        if with_labels:
            a={k:[r['opening']+v['text'] for r,v in zip(rows,out,strict=True)] for k,out in data.items()}
            lines=shuffle(masked(a),m)
            p=Path('review')/s/m
            code=dict(zip(lines,zip(*(ratings(lines,p,f) for f in ['','second']),strict=True),strict=True))
            for k,out in data.items():
                for z,line in zip(out,a[k],strict=True):z['HH']=code[line]==('H','H')
        return rows,ref,data
    rows,ref,x=load(prev,prev)
    new,r,y=load('envelope','rowdose')
    assert rows==new and ref==r
    for k in [('clean',0),('lag_1',0)]:
        for field in x[k][0]:
            diff=np.array([u[field]!=v[field] for u,v in zip(x[k],y[k],strict=True)])
            print(m,k[0],field,len(diff),int(diff[::2].sum()),int(diff[1::2].sum()))

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            for path in ('late/R.late','physical/H.physical'):
                x,_,d=read(Path('outputs/'+path+'.txt.gz'))
                print(path,len(x),len(d))
        elif m!='labels':compare(m,'labels' in sys.argv)
