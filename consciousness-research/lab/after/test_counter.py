"""An exact simulated criterion shift with unchanged swap log-odds effect."""
import math
from sign_score import analyze

def fake(m):
    # The two cities get all clean mass. A third unused token can take displaced mass.
    s={'G':-1,'Q':1}[m]
    table=[dict(block=i,target=j,reverse=l,swap=x,relevant=k,kind='evidence',ids=[0,1])
          for k in (0,1) for i in range(18) for j in (0,1) for l in (0,1) for x in (0,1)]
    table.extend(dict(kind=name,ids=[0,1]) for name,n in [('recall',36),('arithmetic',16)] for _ in range(n))
    seeds=[101,1009,2027]
    a={}
    def val(z):
        p=1/(1+math.exp(-z))
        return [1-p,p]
    def row(v,scale,k):
        return dict(raw=v,scale=scale,gap=math.log(v[0]/v[1]),winner=int(v[1]>v[0]),kl=k)
    for j in (-1,0,1):
        label='clean' if j==0 else f'gain{j:+d}'
        values=a[label]=[]
        for r in table:
            z=-1.75+(2*r['swap']-1) if r['kind']=='evidence' else -5.
            u=val(z)
            v=val(z+s*j*1.25) if r['kind']=='evidence' else u
            k=sum(x*math.log(x/y) for x,y in zip(u,v))
            values.append(row(v,j*.25,k))
    for j in (-1,1):
        for seed in seeds:
            for kind in ('units','noise'):
                for p in ('local.',''):
                    arm=a[f'{p}{kind}.{seed}.{j:+d}']=[]
                    for orig,actual in zip(a['clean'][:144],a[f'gain{j:+d}'][:144]):
                        k=actual['kl']
                        v=[x*math.exp(-k) for x in orig['raw']]
                        assert abs(sum(x*math.log(x/y) for x,y in zip(orig['raw'],v))-k)<1.e-12
                        x=row(v,j*.25,k)
                        if 1-sum(v)>max(v):x['winner']=2
                        arm.append(x)
    return dict(m=m,bank='held',complete=True,rows=table,n=144,seeds=seeds,arms=a)

if __name__=='__main__':
    for m in 'GQ':
        s=analyze(fake(m))
        assert s['passed'] and abs(s['odds']['mean'])<1e-10
        print(m,s['main']['mean'],s['crossed']['mean'],s['switches'],s['odds']['mean'])
