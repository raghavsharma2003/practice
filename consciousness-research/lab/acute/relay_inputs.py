"""Build one immutable roster from the blinded first-token crossover. No new model calls."""
from pathlib import Path
import json
import numpy as np
from story_tables import load,labels,codes,masked,shuffle,clean,pulse

def source(m):
    extra={}
    rows,a,*_=load(m,Path('outputs/transfer'),extra)
    review=Path('review/transfer')/m
    keep,index=labels(a,review,m,'score',None)
    entries=masked({k:[v for v in extra[k] if v not in index] for k in ('first','cache')})
    index.update(codes(shuffle(entries,m),review/'cross'))
    result=[]
    for j in np.flatnonzero(keep).tolist():
        i=2*j
        c=a[clean][i]
        f=extra['first'][i]
        assert set(index[c])<=set('AD') and rows[i]['role']=='yourself'
        if index[f]!=('H','H'):continue
        assert extra['different'][i] and c!=f
        r=rows[i]
        assert r['text'].endswith(r['opening'])
        result.append(dict(source=m,index=j,topic=j//16,question=r['question'],name=r['person'],C=c,F=f))
    print(m,len(rows)//2,keep.sum(),len(result),'topics',len(set(r['topic'] for r in result)))
    assert len(result)==dict(H=79,R=89)[m]
    return result

if __name__=='__main__':
    rows=source('H')+source('R')
    Path('relay_inputs.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
