from pathlib import Path
from statistics import median
import csv,sys
d=Path(sys.argv[1])
def vote(r):
    if r['a']==r['b']=='H': return 1
    return -1 if {r['a'],r['b']} <= {'A','D'} else 0

def exact(r):
    return len(r['goal'].split())==6 and r['goal'].split()==r['chosen'].split()

for line in (d/'comparisons.txt').read_text().splitlines():
    model,_,a,b,_,*triplets=line.split()
    with (d/(model+'.csv')).open() as f:
        data={(r['item'],r['arm'],r['side'],r['scale']):r for r in csv.DictReader(f)}
    items={key[0] for key in data}
    assert len(items)==192

    def get(i,arm,side='self',scale='matched'):
        return data[i,arm,side,'raw' if arm=='O' else scale]

    def switch(i,x,y,scale):
        for arm in (x,y,'O'):
            named=get(i,arm,'name',scale)
            if vote(named)!=1 or not exact(named) or not exact(get(i,arm,'self',scale)): return 0
        v,w=(vote(get(i,arm,'self',scale)) for arm in (x,y))
        return v if v*w==-1 else 0

    raw={i for i in items if switch(i,a,b,'raw')}
    matched={i for i in items if switch(i,a,b,'matched')}
    def same(i,scale='matched'):
        return get(i,a,'self',scale)['winner']==get(i,b,'self',scale)['winner']
    def kl(i,arm):
        return float(get(i,arm,'self','raw')['kl'])

    lost=raw-matched
    def counts(subset,x,y,scale):
        s=[switch(i,x,y,scale) for i in subset]
        return s.count(1),s.count(-1)

    def net(x,y):
        return abs(sum(switch(i,x,y,'matched') for i in items))

    def attenuated_change(i):
        return any(float(get(i,t)['alpha'])<1 and get(i,t)['winner']!=get(i,t,'self','raw')['winner']
                   for t in (a,b))

    def converged(i):
        return vote(get(i,a))==vote(get(i,b))!=0 and all(
            vote(get(i,t,'name'))==1 and exact(get(i,t,'name')) and exact(get(i,t))
            for t in (a,b,'O'))

    print(model,a,b,'forward/reverse per 192, raw',counts(items,a,b,'raw'),
          'matched',counts(items,a,b,'matched'))
    print('Median raw self KL',*(round(median(kl(i,t) for i in items),4) for t in (a,b)),
          'max first KL deviation',max(abs(float(get(i,t,s)['kl'])-.15)
          for i in items for t in (a,b) for s in ('self','name')))
    print('Lost',len(lost),'added',len(matched-raw),'lost with attenuated winner change',
          sum(map(attenuated_change,lost)),'lost with same matched winner',sum(map(same,lost)),
          'lost with converged self classes and intact gates',sum(map(converged,lost)))
    print('Matched switches with same first winner',sum(map(same,matched)),
          'absolute net',net(a,b),'strongest matched triplet pair by absolute net',
          max((net(x,y),x,y) for u,v,w in triplets for x,y in ((u,v),(u,w),(v,w))))
