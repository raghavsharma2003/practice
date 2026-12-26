"""Does the probability shift require a change in the log odds between words?"""
import numpy as np
from pathlib import Path
import sys,json
from files import open_log
from score_learning import write

def decompose(z):
    # shape x, y, item, role, order. Last order axis reverses menu independently of labels.
    x=(z[0]-z[1])/2
    y=(z[:,0]-z[:,1])/2
    def leak(a):return np.abs(a[:,:,1:]).mean()
    def partner(a):return np.abs(a[:,:,1]).mean()
    def own(a,i):return a[:,:,i].mean()
    common=z.mean(axis=(0,1),keepdims=True)
    saturated=np.tanh((z-common)/2)
    xt=(saturated[0]-saturated[1])/2
    return dict(log_leak=leak(x),log_partner=partner(x),log_new=np.abs(x[:,:,2]).mean(),
                log_own1=own(x,0),log_own2=own(y,1),centered=leak(xt),
                centered_partner=partner(xt),intercept=np.abs(common).mean(),
                menu_bias=np.abs(common[...,0]-common[...,1]).mean()/2)

def test():
    x=np.array([1,-1])[:,None,None,None,None]
    y=np.array([1,-1])[None,:,None,None,None]
    role=np.arange(3)[None,None,None,:,None]
    menu=np.array([1,-1])[None,None,None,None,:]
    clean=np.where(role==0,9*x,6*y+2*x)+0*menu
    biased=clean+6*menu
    assert decompose(clean)['log_leak']==decompose(biased)['log_leak']==2.
    assert decompose(clean)['centered']==decompose(biased)['centered']
    for z in [biased,clean]:
        t=np.tanh(z/2)
        print('raw leak',np.abs((t[0]-t[1])[:,:,1:]/2).mean(),
              'own1',((t[0]-t[1])/2)[:,:,0].mean(),'own2',((t[:,0]-t[:,1])/2)[:,:,1].mean(),
              'joint',((t[0,1,:,0]>0)&(t[0,1,:,1]<0)&(t[1,0,:,0]<0)&(t[1,0,:,1]>0)).mean(),
              'log odds leak',decompose(z)['log_leak'])

def extract(file,m,kind):
    with open_log(file) as f:
        assert json.loads(next(f))['model']==m
        for line in f:
            row=json.loads(line)
            if 'lesson' in row:
                select=[i for i,r in enumerate(row['test']) if r['kind']=='transfer']
                lesson=row['lesson']
            elif 'rule' in row:
                if kind=='projection':
                    cfg=row['setting']
                    if [cfg[k] for k in ('material','style','schedule')]!=['distinct','personal','original']:continue
                else:cfg={'dose':-1.}
                for policy,result in [('primary',row),('common',row['frozen'])]:
                    p=np.asarray(result['p'])[:,select]
                    assert np.isfinite(p).all() and (p>0).all()
                    logit=np.log(p[:,:,0])-np.log(p[:,:,1])
                    yield dict(model=m,seed=lesson['seed'],index=lesson['index'],rule=row['rule'],
                        dose=cfg['dose'],policy=policy,**decompose(logit.reshape(2,2,-1,3,2)))

if __name__=='__main__':
    test()
    if len(sys.argv)>1:
        base,kind=Path(sys.argv[1]),sys.argv[2]
        rows=[r for m in 'HR' for r in extract(base/(m+'.'+kind+'.txt'),m,kind)]
        write(rows,base/'odds.csv')
