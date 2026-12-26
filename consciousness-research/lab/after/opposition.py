"""Analyze signed transfer on raw probabilities and unrestricted winners."""
from statistics import mean
import math,json,sys
from pathlib import Path

def score(doc):
    a=doc['arms']
    def vals(key,rel):
        d={}
        for r,v in zip(doc['rows'],a[key]['values'],strict=True):
            if r['kind']=='evidence' and r['relevant']==rel:
                i=r['block'],r['target'],r['reverse'],r['swap']
                assert i not in d
                d[i]=v['raw'][1],v['winner'],r['ids']
        rows=[]
        for (j,k,l,b),(p,w,ids) in sorted(d.items()):
            if not b:continue
            rows.append((p-d[j,k,l,0][0],int(w==ids[1])-int(w==ids[0])))
        assert 2*len(rows)==len(d)
        return rows
    def differences(root,rel):
        return [(p-q,i-j) for (p,i),(q,j) in zip(vals(root+'+',rel),vals(root+'-',rel),strict=True)]
    x=differences('acute',0)
    rms=math.sqrt(mean(v*v for v,_ in x))
    out=dict(rms=rms,acute=mean(v for v,_ in x))
    assert rms>0
    for root in ('gain','noise','units','noise-rate','units-rate','detached','detached-rate'):
        y=differences(root,0)
        z=differences(root,1)
        loss=max(a[root+s]['losses'][k] for k in ('arithmetic','recall') for s in ('+','-'))
        out[root]=dict(B=-mean(p*q for (p,_),(q,_) in zip(x,y,strict=True))/rms,
            D=mean(v for v,_ in y),R=mean(v for v,_ in z),lost=loss,
            opposed=sum(abs(i)==2 and i*r<0 for (r,_),(_,i) in zip(x,y,strict=True)),
            concordant=sum(abs(i)==2 and i*r>0 for (r,_),(_,i) in zip(x,y,strict=True)))
    g=out['gain']
    edge=min(g['B']-out[k]['B'] for k in ('noise','units'))
    out['lead']=g['B']>=.01 and edge>=.005 and g['opposed']>g['concordant'] and g['lost']<=1
    return out

if __name__=='__main__':
    for path in sys.argv[1:]:
        d=json.loads(Path(path).read_text())
        assert d['complete']
        s=score(d)
        print(Path(path).name,s['lead'],'rms, mean X',round(s['rms'],5),round(s['acute'],5))
        for k in ('gain','noise','units','noise-rate','units-rate','detached','detached-rate'):
            v=s[k]
            a=d['methods'][k]
            print(k,'B D R opposed concordant lost dose audit eta',*[round(v[x],5) for x in ('B','D','R','opposed','concordant','lost')],
                *[round(a[x],7) for x in ('kl','audit','rate')])
