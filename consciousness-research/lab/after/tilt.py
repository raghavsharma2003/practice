"""Predict changes in taught answers from the untaught person's word preferences."""
import math,json,sys
from pathlib import Path
import numpy as np

def gap(x):
    a,b=x['raw']
    return math.log(a/b)

def check(d):
    for k in ('ordinary','exchange','order','constant','pairmean'):
        var=err=hits=count=both=flips=0
        floor=[]
        for l in d['lessons']:
            x={}
            for j,r in enumerate(l['test']):
                base=gap(l['base'][j])
                delta=np.array([gap(w[k]['scores'][j])-base for w in l['worlds']])
                x[r['block'],r['role'],r['order']]=base,delta
            assert len(x)==48
            for b in range(8):
                shifts=np.stack([x[b,i,o][1] for i in range(3) for o in range(2)])
                floor.extend(np.ptp(shifts,axis=0)/2)
                for o in (0,1):
                    external=x[b,2,o][1]
                    for i in (0,1):
                        intercept,y=x[b,i,o]
                        var+=sum(y*y)
                        err+=sum((y-external)**2)
                        truth=(intercept+y)>0
                        pred=(intercept+external)>0
                        count+=2
                        hits+=int(sum(truth==pred))
                        if truth[0]!=truth[1]:
                            both+=int(np.array_equal(truth,pred))
                            flips+=1
        print(k,'1-SSE/SS0',round(1-err/var,6),'winners',hits,count,'world switches explained',both,flips,
              'median minimax logit error',round(float(np.median(floor)),5))
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name)
        check(json.loads(Path(f).read_text()))
