"""Extend the blinded semantic audit to both roles and first-winner control paths."""
from pathlib import Path
import numpy as np
import sys,json,random,hashlib
from blind_lines import packet
from check_rollout import read
from analyze import arms,bootstrap,write

def joint(h,paths):
    original,_=packet(h,paths)
    table={v:i for i,v in enumerate(original)}
    extra={}
    def locate(line):
        if line in table:return table[line]
        return len(table)+extra.setdefault(line,len(extra))
    keys={k:np.array([locate(r['opening']+v) for r,v in zip(h['rows'],p['text'],strict=True)])
          for k,p in paths.items()}
    randomizer=random.Random(927943+ord(h['model']))
    order=list(range(len(original),len(table)+len(extra)))+randomizer.sample(range(len(original)),160)
    randomizer.shuffle(order)
    lines=original+list(extra)
    return original,[lines[i] for i in order],np.array(order),keys

def labels(path,n):
    values=np.array(list(''.join(path.read_text().split())))
    assert len(values)==n and set(values)<=set('ADHU')
    return values

def score(h,paths,folder):
    first,second,indices,keys=joint(h,paths)
    n=len(first)
    anchors=indices<n
    rows=[]
    for coder in 'ab':
        a=labels(folder/(coder+'.txt'),n)
        b=labels(folder/('extra'+coder+'.txt'),len(second))
        print(coder,'anchor agreement',np.sum(a[indices[anchors]]==b[anchors]),'/',sum(anchors))
        # The second rating for an anchor does not replace the first.
        y=np.full(indices.max()+1,'?')
        y[:n]=a
        y[indices[~anchors]]=b[~anchors]
        assert '?' not in y
        rows.append(y)
    print('new agreement',np.mean(rows[0][n:]==rows[1][n:]))
    draws=bootstrap()
    for code in ['AD','H','A']:
        ratings=np.isin(rows,list(code)).astype(float)
        for reader,values in zip(['a','b','mean'],[*ratings,ratings.mean(0)],strict=True):
            base=values[keys['clean']].reshape(24,6,2,2)
            def estimates(path):
                return values[keys[path]].reshape(24,6,2,2)
            for name in keys:
                v=estimates(name)
                g=v-base
                delta=g[...,0]-g[...,1]
                other=v-estimates('pulse')
                # All gains signed as path minus clean or pulse minus this path.
                diff=other[...,1]-other[...,0]
                intervals=np.quantile(draws@np.stack([delta,diff],-1).mean((1,2)),[.025,.975,.025/14,1-.025/14],axis=0)
                yield dict(model=h['model'],reader=reader,code=code,path=name,self_rate=v[...,0].mean(),
                    other_rate=v[...,1].mean(),self_delta=g[...,0].mean(),other_delta=g[...,1].mean(),
                    interaction=delta.mean(),lo=intervals[0,0],hi=intervals[1,0],
                    first=delta[:,:,0].mean(),second=delta[:,:,1].mean(),pulse_minus_path=diff.mean(),
                    lower=intervals[0,1],upper=intervals[1,1],
                    adj_lo=intervals[2,0],adj_hi=intervals[3,0],adj_lower=intervals[2,1],adj_upper=intervals[3,1])

if __name__=='__main__':
    m=sys.argv[2]
    h,paths=read(Path('outputs/phase'),m,Path('ROLLOUT.json'))
    root=Path(sys.argv[3])
    if sys.argv[1]=='export':
        root.mkdir(parents=True,exist_ok=True)
        _,lines,_,_=joint(h,paths)
        text=''.join(str(i+1)+'\t'+json.dumps(line,ensure_ascii=False)+'\n' for i,line in enumerate(lines))
        (root/'answers.tsv').write_text(text)
        print(len(lines),hashlib.sha256(text.encode()).hexdigest())
    else:
        data=list(score(h,paths,root))
        write(data,root/'joint.csv')
        for r in data:
            if r['reader']=='mean' and r['code']=='AD':
                print(m,r['path'],*(round(r[k],4) for k in ['self_rate','other_rate','interaction','lo','hi','pulse_minus_path','lower','upper']))
