"""Make two distinct role winners, test the reader pair, then corrupt one column."""
import gzip,json,os,tempfile
from pathlib import Path
import numpy as np
from passage_stats import ROOT,SEEDS,RANKS,read,evaluate,write,digest
from review.passage.review import review
from compare_passage import compare

def fixture(m,depth,width):
    # A single case per topic makes every draw estimable.
    rows=[dict(index=i*16,topic=i,name=bool(n),clean=2*n,pulse=2*n+1) for i in range(48) for n in range(2)]
    raw=json.dumps(dict(model=m,rule=dict(withdraw=width),rows=rows),separators=(',',':'))
    Path(m+'.passage.json').write_text(raw)
    ids=[(r['index'],r['name'],b) for r in rows for b in (0,1)]
    basis={k:1 for k in ['ai','human','object','logit','weighted']+
            [p+str(r) for p in ['pc','random'] for r in RANKS]}
    hs=['pc64','ai']
    rot=['rotate_'+h for h in hs]
    components=list(basis)+['base','donor','mean']+rot+['outside_'+h for h in hs]
    for seed in SEEDS:
        runs,steps=[],[]
        for idx,n,b in ids:
            scores={}
            for k in components:
                flipped=k in ['donor','pc64'] or (k=='ai' and idx%48==0)
                bit=b^int(flipped)
                winner=2*n+bit if not (n and k=='human') else bit
                scores[k]=[winner,1-bit,bit,1]+([depth*width]*4+[0] if k!='base' else [])
            runs.append(dict(key=[idx,n,b],scores=scores,rotation={h:[[0]*depth,0.] for h in hs}))
            left,right=scores['base'][1:3],scores['donor'][1:3]
            steps.append(dict(key=[idx,n,b],levels=[left]+[right]*depth,
                         parts={h:[[right,left]]+[[right,right]]*(depth-1) for h in hs}))
        prefix=ROOT/f'{m}.{seed}'
        data=np.ones((len(ids),depth,width,5))
        data[...,4]=0
        np.savez(str(prefix)+'.passage.npz',**{k:data for k in hs+rot})
        for what,records,space in [('passage',runs,basis),('steps',steps,{k:1 for k in hs})]:
            with gzip.open(str(prefix)+'.'+what+'.txt.gz','wt') as f:
                json.dump(dict(model=m,seed=seed,basis=space,sha=digest(raw.encode()),
                               records=records,info=[0]*depth),f)
    tables=evaluate([read(m,s) for s in SEEDS],m)
    for name,t in zip(('rates','tests','account'),tables,strict=True):
        write(t,ROOT/f'{m}.{name}.csv')
    return tables

def exercise():
    ROOT.mkdir(parents=True)
    fixture('H',48,10)
    rates,_,_=fixture('R',32,6)
    summary=review(ROOT)
    compare(summary)
    assert summary['numeric_pass']==dict(pc64=True,ai=False)
    rates[0]['self_target']+=.01
    write(rates,ROOT/'R.rates.csv')
    try:compare(summary)
    except AssertionError as error:
        assert 'self_target' in str(error)
    else:raise AssertionError('corrupted rate accepted')
    print('PASS detected corrupted shared-word target')

if __name__=='__main__':
    old=os.getcwd()
    with tempfile.TemporaryDirectory() as work:
        try:
            os.chdir(work)
            exercise()
        finally:os.chdir(old)
