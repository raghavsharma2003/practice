"""Post-lock sensitivity to oracle control allocation, reference ROBUST.md."""
import json,sys,numpy as np
from pathlib import Path

def run(m,folder):
    b=json.loads((Path(folder)/f'{m}.triangle.json').read_text())['blocks']
    idx=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(x):
        means=x.mean(1)
        return [means.mean(),*np.quantile(means[idx].mean(1),[.025,.975])]
    def field(col,name='flip_prob'):
        return np.array([[r[col][name] for r in block['rows'][:6]] for block in b])
    keys=[k for k in b[0]['rows'][0] if k.startswith(('gauss','units'))]
    estimates={}
    for k in keys:
        v=dict(raw_gain=interval(field('keys','raw')[:,:,1]-field(k,'raw')[:,:,1]))
        if not k.endswith('-raw'):
            a=field(k,'scale')
            best=np.maximum.reduce([field(k),field(k+'-raw'),field('clean')])
            for lim in [10,100]:
                extreme=(a>lim)|(a<1/lim)
                v[str(lim)]=dict(perfect_rows=int(extreme.sum()),
                    lead=interval(field('keys')-np.where(extreme,1.,best)))
        estimates[k]=v
    oracle={}
    for name in ['flip_prob','raw']:
        x=field('keys',name)
        opt=np.maximum.reduce([field(k,name) for k in keys])
        diff=x-opt
        if diff.ndim==3:diff=diff[:,:,1]
        oracle[name]=interval(diff)
    obj=dict(controls=estimates,oracle=oracle)
    (Path(folder)/f'{m}.robust.json').write_text(json.dumps(obj,allow_nan=False,sort_keys=True,indent=1)+'\n')
    for lim in ['10','100']:
        print(m,lim,min((a[lim]['lead'],k,a[lim]['perfect_rows']) for k,a in estimates.items() if lim in a))
    print('raw',min((a['raw_gain'],k) for k,a in estimates.items()),'oracle',oracle)
if __name__=='__main__':run(*sys.argv[1:])
