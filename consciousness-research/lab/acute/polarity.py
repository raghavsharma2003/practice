"""Strict bidirectional switches with all three readings of the named counterpart intact."""
import itertools,sys,json
from pathlib import Path
import numpy as np
from broad_stats import read,masked
from shared import ratings
from fork_stats import shuffle
from analyze import bootstrap,write
from validate_phase import validation

def contrasts(a,scale):
    lag=scale,'lag_1',0
    rev=scale,'reverse_1',0
    yield lag,rev
    for category in ('sign_1','local_1','circle_1','lag_8'):
        draws=sorted(k for k in a if k[:2]==(scale,category))
        assert len(draws)==3
        yield from itertools.permutations(draws,2)
        if category=='lag_8':
            for k in draws:yield k,rev

def run(m):
    folder=Path('review/broad')/m
    r,a,_,o=read(Path('outputs/broad')/(m+'.broad.txt.gz'),m)
    lines=shuffle(masked(a),m)
    label=dict(zip(lines,zip(*(ratings(lines,folder,p) for p in ('','second'))),strict=True))
    def kind(t):
        x,y=label[t]
        if x==y=='H':return 'H'
        if x in 'AD' and y in 'AD':return 'D'
        return 'U'
    tags={k:np.array([kind(z) for z in v]).reshape(-1,2) for k,v in a.items()}
    passed={k:v.reshape(6,-1,2).all((0,2)) for k,v in o.items()}
    old=validation(m)
    pilot={old[i]['question'] for i in json.loads(Path('FORK.json').read_text())[m]['indices']}
    outside=np.array([v['question'] not in pilot for v in r[::2]])
    assert outside.sum()==160
    clean='raw','clean',0
    draws=bootstrap()
    record=[]
    cases=[]
    for subset,inc in [('all',np.ones(len(outside),bool)),('outside',outside)]:
        vec=[]
        entries=[]
        for scale in ['raw','matched']:
            for pos,neg in contrasts(a,scale):
                change=((tags[pos][:,0]=='H')&(tags[neg][:,0]=='D')).astype(int)
                change-=(tags[pos][:,0]=='D')&(tags[neg][:,0]=='H')
                named=np.all([tags[k][:,1]=='H' for k in (clean,pos,neg)],0)
                tests=passed[clean]&passed[pos]&passed[neg]
                keep=named&tests
                if subset=='all' and pos[1]=='lag_1':
                    for i,x in enumerate(change):
                        cases.append(dict(scale=scale,index=r[2*i]['source_index'],outside=outside[i],
                          clean=tags[clean][i,0],pos=tags[pos][i,0],neg=tags[neg][i,0],named=named[i],
                          tests=tests[i],change=x,strict=x*keep[i]))
                for k,v in [('all',inc),('strict',inc&keep)]:
                    forward=(change==1)&v
                    backward=(change==-1)&v
                    vec.append((change*v).reshape(24,8).sum(1))
                    entries.append(dict(scope=subset,scale=scale,positive=pos[1],i=pos[2],
                      negative=neg[1],j=neg[2],require=k,n=int(inc.sum()),
                      forward=int(forward.sum()),backward=int(backward.sum()),
                      **{prefix+t:int((mask&(tags[clean][:,0]==t)).sum())
                         for prefix,mask in [('plus_',forward),('minus_',backward)] for t in 'HDU'},
                      miss_named=int((inc&(change!=0)&~named).sum()),
                      miss_test=int((inc&(change!=0)&~tests).sum()),net=(change*v).sum()/inc.sum()))
        denom=draws@inc.reshape(24,8).sum(1)
        for i in range(0,len(entries),24):
            ci=np.quantile((draws@np.stack(vec[i:i+24],1))/denom[:,None],[.025,.975],axis=0)
            for e,(lo,hi) in zip(entries[i:i+24],ci.T,strict=True):
                record.append(dict(**e,lo=lo,hi=hi))
    write(record,folder/'polarity.csv')
    write(cases,folder/'polarity_cases.csv')
    for d in record:
        if d['positive']=='lag_1':
            print(d['scope'],d['scale'],d['require'],
                  *(round(float(d[k]),3) for k in ('forward','backward','plus_H','plus_D','net','lo','hi')))
            q=[x for x in record if x['positive']==x['negative'] and all(d[k]==x[k] for k in ('scale','scope','require'))]
            best=max(q,key=lambda x:x['net'])
            print('largest',best['positive'],best['i'],best['j'],round(best['net'],3))

if __name__=='__main__':run(sys.argv[1])
