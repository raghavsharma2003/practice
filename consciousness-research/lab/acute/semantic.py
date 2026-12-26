"""Do the paired switch counts survive a reader who sees the actual question?"""
from pathlib import Path
import numpy as np
import csv,sys,random
from broad_stats import read,masked
from fork_stats import export,shuffle
from premise_stats import judge
from analyze import write,bootstrap

def data(m):
    rows,a,_,ok=read(Path('outputs/broad')/(m+'.broad.txt.gz'),m)
    # Compare full intervention and its reverse with the strongest strict raw within-class contrast.
    best=max((x for x in csv.DictReader(open('review/broad/'+m+'/polarity.csv'))
        if x['scope']=='all' and x['scale']=='raw' and x['require']=='strict' and x['positive']==x['negative']),
        key=lambda x:float(x['net']))
    ks=[('raw','clean',0),('raw','lag_1',0),('raw','reverse_1',0)]
    ks.extend([('raw',best['positive'],int(best[x])) for x in ('i','j')])
    prompts={k:[r['question']+' || '+v for r,v in zip(rows,a[k],strict=True)] for k in ks}
    return rows,ks,prompts,ok

def check(m):
    rows,ks,prompts,ok=data(m)
    packet=masked(prompts)
    if sys.argv[2]=='export':
        export(packet,m,Path(sys.argv[3]))
        return
    folder=Path('review/semantic')/m
    unique=shuffle(packet,m)
    labels=judge(unique,folder,'')
    reader=dict(zip(unique,labels,strict=True))
    c={k:np.asarray([reader[s] for s in words]).reshape(-1,2) for k,words in prompts.items()}
    old=[x for x in csv.DictReader(open('review/broad/'+m+'/polarity_cases.csv')) if x['scale']=='raw']
    assert len(old)==len(rows)//2==192
    cases=[]
    draws=bootstrap()
    summary=[]
    for i in [1,3]:
        clean,pos,neg=ks[0],ks[i],ks[i+1]
        tested=np.all([ok[k].reshape(6,-1,2).all((0,2)) for k in [clean,pos,neg]],axis=0)
        named=np.all([c[k][:,1]=='P' for k in [clean,pos,neg]],axis=0)
        plus=(c[pos][:,0]=='P')&(c[neg][:,0]=='N')
        minus=(c[neg][:,0]=='P')&(c[pos][:,0]=='N')
        y=(plus.astype(int)-minus)*named*tested
        lo,hi=np.quantile(draws@y.reshape(24,8).mean(1),[.025,.975])
        summary.append(dict(pos=str(pos),neg=str(neg),forward=(y==1).sum(),backward=(y==-1).sum(),
             net=y.mean(),lo=lo,hi=hi))
        print(summary[-1])
        if i==1:
            for j,r in enumerate(old):
                assert int(r['index'])==rows[2*j]['source_index']
                cases.append(dict(index=r['index'],old=r['strict'],new=y[j],clean=c[clean][j,0],
                  positive=c[pos][j,0],negative=c[neg][j,0],named=named[j],tests=tested[j]))
            both=[j for j,x in enumerate(cases) if x['old']=='1' and x['new']==1]
            print(m,'retained',len(both))
            for initial in ['N','P']:
                example=next((j for j in both if c[clean][j,0]==initial and old[j]['outside']=='True'),None)
                if example is not None:
                    print('first outside with clean',initial,old[example]['index'])
                    for k in [neg,clean,pos]:print(k[1],prompts[k][example*2])
    write(summary,folder/'summary.csv')
    write(cases,folder/'cases.csv')

if __name__=='__main__':check(sys.argv[1])
