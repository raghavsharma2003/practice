"""Recreate masked packets. Provide the reviewer only the packet directory."""
import gzip,json,random,sys
from pathlib import Path
from interviews import count

def mask(folder,out,lock,m):
    spec=json.loads(lock.read_text())[m]
    labels=['pulse']+[k+str(s) for s in spec['seeds'] for k in ['units','noise']]
    names=labels.copy()
    random.Random((197329 if 'bank' in spec else 136819)+ord(m)).shuffle(names)
    print(m,names)
    def compact(v):
        return {k:v[k] for k in ['ids','target','values','kl','bc','mass','tie']}
    with gzip.open(folder/(m+'.held.txt.gz'),'rt') as f,gzip.open(out/(m+'.rows.gz'),'wt') as g:
        next(f)
        for offset in range(0,count(spec.get('bank')),64):
            b=json.loads(next(f))
            assert b['stage']=='data' and b['form']=='plain' and b['offset']==offset
            a={}
            for label in labels:
                r=json.loads(next(f))
                assert r['arm']==label
                a[label]=compact(r['matched'])
            print(json.dumps(dict(rows=b['rows'],c=compact(b['clean']),b=compact(b['base']),
                                  arms=[a[name] for name in names])),file=g)
        for line in f:
            row=json.loads(line)
            if row.get('stage')!='capability':continue
            d={}
            for label in labels:
                r=json.loads(next(f))
                assert r['arm']==label
                d[label]=dict(raw=r['raw'],matched=r['matched'],kl=r['kl'])
            print(json.dumps(dict(**row,arms=[d[name] for name in names])),file=g)

if __name__=='__main__':
    folder,out,lock=map(Path,sys.argv[1:4])
    out.mkdir(exist_ok=True,parents=True)
    for m in sys.argv[4:] or ['H','R']:mask(folder,out,lock,m)
