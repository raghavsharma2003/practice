"""Post hoc logit transport, with donor topics held fixed. See CROSS.md."""
from pathlib import Path
import json,sys
import numpy as np
from evaluate import order_floor,softmax,kl,h2,dose
def summarize(v):
    by_topic=v.reshape(12,4).mean(1)
    i=np.random.default_rng(71319).integers(12,size=(20000,12))
    return [by_topic.mean(),*np.quantile(by_topic[i].mean(1),[.025,.975])]
def run(m,path,out):
    def read(k):
        return np.concatenate([np.load(Path(path)/m/f'{k}-{off}.npy') for off in range(0,96,32)]).astype(float)
    clean,bases=read('clean'),read('base')
    change=read('pulse')-clean
    bygroup=change.reshape(12,4,2,-1).sum(1)
    external=(bygroup.sum(0)-bygroup)/44
    output=[]
    for i,(z,l,u) in enumerate(zip(clean,bases,change,strict=True)):
        p,b=softmax(z),softmax(l)
        target=kl(p,softmax(z+u))
        f=order_floor(z,b)
        d=h2(p,b)
        row={}
        for op,vector in [('pulse',u),('paired',change[i^1]),('pooled',external[i//8].mean(0)),('role',external[i//8,i%2])]:
            y,a=dose(z,p,z+vector,target)
            row[op]=dict(gain=f-order_floor(y,b),scale=a,actual=d-h2(b,softmax(y)))
        output.append(row)
    effects={op:np.array([r[op]['gain'] for r in output]).reshape(48,2) for op in output[0]}
    summary={}
    for op,x in effects.items():
        delta=x[:,0]-x[:,1]
        diff=effects['pulse']-x
        summary[op]=dict(self=summarize(x[:,0]),other=summarize(x[:,1]),
                         interaction=summarize(delta),pulse_lead=summarize(diff[:,0]-diff[:,1]))
    print(m,summary,flush=True)
    (Path(out)/f'{m}.cross.json').write_text(json.dumps(dict(summary=summary,rows=output),
                                          sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
