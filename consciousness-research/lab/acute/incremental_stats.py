"""Check against sampling log probabilities, then re-evaluate the frozen decisions."""
from pathlib import Path
import json,gzip,sys
import numpy as np
from incremental import extract,incoming,panel,blocks,tokenizer
from triad_stats import data,assignment,masked,codes,shuffle,counts,bootstrap,write

ROOT=Path('outputs/incremental')

def read(m,dev=None):
    rows=panel(m,tokenizer(m,1))
    ids,original,diagonal=extract(m,dev)
    assert np.array_equal(ids,np.load(incoming(m,dev))['ids'])
    score=np.full_like(original,np.nan)
    with ((dev/(m+'.incremental.txt')).open() if dev else gzip.open(ROOT/(m+'.incremental.txt.gz'),'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,rows=rows,shape=list(ids.shape))
        for sl in blocks(rows):
            for j,a,r,i in np.ndindex((*ids.shape[:3],3)):
                x=take()
                ix=(j,a,r,slice(sl.start//3,sl.stop//3),i)
                assert x['pos']==[sl.start,j,a,r,i] and np.array_equal(x['ids'],ids[ix])
                assert np.shape(x['lp'])==score[ix].shape
                score[ix]=x['lp']
        assert take()==dict(complete=True) and not f.read()
    assert np.isfinite(score).all() and score.max()<=1e-9
    for k in range(3):
        assert np.max(abs(score[:,0,...,k,k,:]-diagonal[...,k,:]))<1.e-8
    assert np.max(abs(score[...,0]-original[...,0]))<1.e-8
    for j,arm in enumerate(('clean','full')):
        gaps=abs(score[:,j]-original[:,j])
        print(m,arm,'stepwise clean diagonal and first checks passed. Per-token abs mean, max',
              gaps.mean(),gaps.max())
    return score,ids,original

def compare(m):
    score,ids,original=read(m)
    d=data(m)
    assert np.array_equal(d['ids'][:,:2,...,:12],ids)
    assert np.array_equal(d['lp'][:,:2],original)
    display=d['display']
    mapping=codes(shuffle(masked(dict(all=display.ravel().tolist())),m),Path('review/triad')/m)
    h=np.array([mapping[v]==('H','H') for v in display.ravel()]).reshape(display.shape)
    elig=(h&d['passed']).all(-1)
    w=counts(bootstrap('transfer'))
    def analyze(x):
        return [r for r in assignment(x,h,w) if r['group'] in ('clean','lag_1')]
    before=analyze(d)
    d['lp'][:,:2]=score
    after=analyze(d)
    write(after,ROOT/(m+'.assignment.csv'))
    deltas=[]
    for p,q in zip(before,after,strict=True):
        if p['passed'] is None:continue
        assert p['n']==q['n'] and p['metric']==q['metric']
        ok=p['n']>0 and abs(q['mean']-p['mean'])<=.03 and p['passed']==q['passed']
        print(m,p['metric'],p['mean'],q['mean'],p['passed'],q['passed'],'stable',ok)
        deltas.append(ok)
    table=[]
    for a in range(2):
        first=len(table)
        for i,j in ((0,1),(0,2),(1,2)):
            def gap(x):
                v=x[:,a].sum(-1)
                return (v[...,i,i]+v[...,j,j])-(v[...,i,j]+v[...,j,i])
            p,q=gap(original),gap(score)
            for s,r,k in np.argwhere(elig[:,a]):
                u=(s,r,k)
                table.append(dict(arm=a,seed=80231+s,repeat=r,question=k,left=i,right=j,
                                  batched=p[u],stepwise=q[u],same=np.sign(p[u])==np.sign(q[u])))
        same=np.mean([z['same'] for z in table[first:]]) if first<len(table) else 0.
        print(m,a,'equal decisions',same,len(table)-first)
    if table:write(table,ROOT/(m+'.decisions.csv'))
    print(m,'incremental robustness',len(deltas)==2 and all(deltas) and same>=.95)

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':read(m,Path(sys.argv[2]))
    elif sys.argv[2]=='check':read(m)
    else:
        assert sys.argv[2]=='score'
        compare(m)
