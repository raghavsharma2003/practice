"""Describe the masked trajectories themselves, not just the gap from dense."""
import sys
from event_stats import *
def distribution(folder,m):
    table=read(folder,m)
    for rule in rules(m):
        for dose in [None,*DOSES]:
            x=np.stack([table[tuple(rule),a,dose] for a,_,_ in arms()])
            gain=x[:,0].mean((1,2,3))
            first=x[:,0,...,0].mean((1,2))
            delta=x[:,0,...,0]-x[:,0,...,1]
            effect=delta.mean((1,2,3))
            h=x[:,1,...,0].mean((1,2,3))
            for name,j in zip(['dense','subset','gaussian'],[slice(1),slice(1,len(UNIT)+1),slice(1+len(UNIT),None)]):
                dx=effect[j]
                y=gain[j]
                dy=y[:,0]
                qualify=(dy>=.005)&(dx>=.005)
                healthy=(qualify&(y.sum(1)>0)&(first[j].min(1)>0)&(h[j]>0)&
                        (delta[j].mean((1,2)).min(1)>0))
                yield dict(model=m,rule=':'.join(map(str,rule)),dose=str(dose),group=name,n=len(dx),
                    positive=sum(dy>0),joint=sum(qualify),direction=sum(healthy),
                    minimum=dy.min(),maximum=dy.max(),median= np.median(dy),
                    median_other=np.median(y[:,1]),median_diff=np.median(dx),min_diff=dx.min(),
                    max_diff=dx.max(),mean_kl=x[j,3].mean())

if __name__=='__main__':
    folder=Path(sys.argv[1])
    for m in sys.argv[2:]:
        data=list(distribution(folder,m))
        write(data,folder/(m+'.subsets.csv'))
        for r in data:
            if '/' not in r['rule'] and r['dose']=='0.08' and r['group']=='subset':
                print(r['rule'],r['positive'],r['joint'],r['direction'],
                      *(round(r[k],5) for k in ['minimum','maximum','median','median_other','median_diff']))
