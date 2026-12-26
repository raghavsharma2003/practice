"""Single presentation per unique self answer. Withhold prompt pair and path identity."""
import sys,json,random,hashlib
from pathlib import Path
import numpy as np
from check_rollout import read
from analyze import bootstrap,write

def packet(h,paths):
    labels=['clean','pulse','carry','maintain','raw','base']
    assert len(h['rows'])==576
    groups={}
    unique={}
    for label in labels:
        values=paths[label]['text'][::2]
        groups[label]=[unique.setdefault(r['opening']+v,len(unique)) for r,v in zip(h['rows'][::2],values,strict=True)]
    indices=list(range(len(unique)))
    random.Random(170123+ord(h['model'])).shuffle(indices)
    rank=np.argsort(indices)
    out={k:rank[v] for k,v in groups.items()}
    lines=list(unique)
    return [lines[i] for i in indices],out

def export(folder,m):
    h,paths=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    lines,_=packet(h,paths)
    folder.mkdir(parents=True,exist_ok=True)
    payload=''.join(str(i+1)+'\t'+json.dumps(line,ensure_ascii=False)+'\n' for i,line in enumerate(lines))
    (folder/'answers.tsv').write_text(payload)
    print(m,len(lines),hashlib.sha256(payload.encode()).hexdigest())

def summary(m,directory):
    h,paths=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    lines,idx=packet(h,paths)
    ratings=[]
    for coder in ['a','b']:
        entries=(directory/(coder+'.txt')).read_text().split()
        letters=''.join(entries)
        assert set(letters)<=set('ADHU') and len(letters)==len(lines)
        ratings.append(np.array(list(letters)))
    print('unique answer agreement',np.mean(ratings[0]==ratings[1]))
    ix=bootstrap()
    for code in ['AD','A','H']:
        indicators=np.array([np.isin(r,list(code)).astype(float) for r in ratings])
        for who,flags in zip(['a','b','mean'],[*indicators,indicators.mean(0)],strict=True):
            data={k:flags[v].reshape(24,6,2) for k,v in idx.items()}
            for start,stop in [('clean',k) for k in ['base','raw','pulse','carry','maintain']]+[
                               ('pulse','carry'),('carry','maintain')]:
                y=data[stop]-data[start]
                lo,hi=np.quantile(ix@y.mean((1,2)),[.025,.975])
                yield dict(model=m,coder=who,code=code,start=start,stop=stop,
                    before=data[start].mean(),after=data[stop].mean(),diff=y.mean(),
                    first=y[:,:,0].mean(),second=y[:,:,1].mean(),lo=lo,hi=hi)

if __name__=='__main__':
    m=sys.argv[2]
    folder=Path(sys.argv[3])
    if sys.argv[1]=='export':export(folder,m)
    else:
        rows=list(summary(m,folder))
        write(rows,folder/'ratings.csv')
        for r in rows:
            if r['code']=='AD' and r['coder']=='mean':
                print(r['start'],r['stop'],*(round(r[k],4) for k in ['before','after','diff','lo','hi']))
