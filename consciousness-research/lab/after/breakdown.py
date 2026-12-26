"""A four-world identity. Distinguish conflict improvement from agreement damage."""
from pathlib import Path
import numpy as np
import json,sys
from score_learning import write

def breakdown(t):
    # [x, y, item, recipient, order]
    s=(t[0]-t[1])/2
    p=(t[:,0]-t[:,1])/2
    m=s.mean(0)
    interaction=(s[0]-s[1])/2
    direct=np.abs(s).mean(0)
    np.testing.assert_allclose(direct,np.maximum(abs(m),abs(interaction)),atol=1e-12)
    a=(t[0,0]-t[1,1])/2
    c=(t[0,1]-t[1,0])/2
    np.testing.assert_allclose(m,(a+c)/2,atol=1e-12)
    np.testing.assert_allclose(p.mean(0),(a-c)/2,atol=1e-12)
    d={}
    for i,label in enumerate(('first','partner','new')):
        for k,v in [('agree',a),('conflict',c if i==0 else -c),('signed',m),
                     ('abs_main',abs(m)),('excess',direct-abs(m)),('total',direct),
                     ('abs_partner',abs(p).mean(0))]:
            d[label+'_'+k]=v[:,i].mean()
    return d

def decompose(f):
    with f.open() as h:
        model=json.loads(next(h))['model']
        for line in h:
            data=json.loads(line)
            if 'lesson' in data:
                l=data['lesson']
                take=[i for i,r in enumerate(data['test']) if r['kind']=='transfer']
            elif 'config' in data:
                band,site=data['config']
            elif 'rule' in data:
                t=np.array(data['p'])[:,take].reshape(2,2,-1,3,2,2)
                d=breakdown(t[...,0]-t[...,1])
                alpha=np.array(data['alpha']).reshape(2,2)
                d['scale_change_x']=np.max(np.abs(alpha[0]-alpha[1])/alpha.mean(0))
                d['scale_change_y']=np.max(np.abs(alpha[:,0]-alpha[:,1])/alpha.mean(1))
                yield dict(model=model,seed=l['seed'],index=l['index'],band=band,site=site,rule=data['rule'],**d)

if __name__=='__main__':
    folder=Path(sys.argv[1])
    write([r for f in sorted(folder.glob('*.development.txt')) for r in decompose(f)],folder/'parts.csv')
