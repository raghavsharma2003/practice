"""Instrument the original first-decision worker without changing its output tape."""
from pathlib import Path
import gzip,json,sys
import numpy as np
import torch
import first_cost as fc

def check(c,z,levels,full,raw):
    device=c.device
    p=torch.tensor(raw['choices'],device=device)
    a=torch.tensor(raw['alpha'],dtype=torch.float64,device=device)
    width=torch.maximum(torch.ones_like(a),2*a)*2**-28
    def inspect(t):
        y=c.double()+t[:,None]*(z.double()-c.double())
        v=y.topk(2,1).values
        return torch.stack([fc.gap(c,y),y.argmax(1).double(),v[:,0]-v[:,1]],1)
    res=[]
    for i in range(len(a)):
        fixed=full and fc.DOSES[i]==1.
        w=0 if fixed else width[i]
        res.append(torch.stack([inspect((a[i]-w).clamp_min(0)),inspect(a[i]),inspect(a[i]+w)],1))
    result=torch.stack(res)
    assert torch.equal(p,result[:,:,1,1].long())
    return result.tolist()

def test():
    # Exhibits the numerical failure. The instrument must not certify
    # an identical direction that returned the wrong ID after scaling.
    c=torch.tensor([[0.,1.]])
    z=torch.zeros_like(c)
    levels=torch.outer(torch.tensor(fc.DOSES,dtype=torch.float64),fc.gap(c,z))
    raw=fc.calibrate(c,z,levels,False)
    v=np.asarray(check(c,z,levels,False,raw))
    assert v[1,0,0,1]!=v[1,0,2,1]
    print('PASS unstable winner rejected',v[1,0,:,1])

def run(m,folder,smoke):
    original=fc.calibrate
    with (folder/(m+'.edges.txt')).open('x') as f:
        def record(c,z,levels,full):
            out=original(c,z,levels,full)
            print(json.dumps(check(c,z,levels,full,out),allow_nan=False,separators=(',',':')),file=f,flush=True)
            return out
        fc.calibrate=record
        try:fc.collect(m,folder,smoke)
        finally:fc.calibrate=original

def audit(m,root=Path('outputs/price_replay')):
    def op(label):
        path=root/(m+'.'+label+'.txt')
        return path.open() if m in 'gq' else gzip.open(str(path)+'.gz','rt')
    count=0
    slack=1.e9
    smallest=1.e9
    unstable=unbracketed=near=0
    with op('price') as f,op('edges') as edges:
        for line in f:
            r=json.loads(line)
            if 'reports' not in r:continue
            levels=np.outer(fc.DOSES,r['reports'][0]['raw'])
            for j,tape in enumerate(r['reports']):
                v=np.asarray(json.loads(next(edges)))
                assert v.shape==(*levels.shape,3,3) and np.isfinite(v).all()
                ids=v[:,:,:,1]
                assert np.array_equal(ids[:,:,1],tape['choices'])
                np.testing.assert_allclose(v[:,:,1,0],tape['kl'],atol=1.e-9,rtol=0)
                fixed=np.zeros_like(levels,bool)
                if not j:fixed[1]=True
                unused=~fixed
                count+=v.shape[0]*v.shape[1]
                unstable+=int(np.any(ids!=ids[:,:,[1]],2).sum())
                near+=int(np.any(v[:,:,:,2]<=1.e-10,2).sum())
                margins=np.minimum(levels-v[:,:,0,0],v[:,:,2,0]-levels)
                unbracketed+=int(((margins<=1.e-12)&unused).sum())
                slack=min(slack,margins[unused].min())
                smallest=min(smallest,v[:,:,:,2].min())
        assert not edges.read() and count
    print(m,'decisions',count,'unstable',unstable,'near',near,'unbracketed',unbracketed,
          'min KL slack',slack,'min logit margin',smallest)
    if m in 'RH':
        assert count==1536*14*3
        assert not unstable+unbracketed+near

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='audit':audit(sys.argv[2],*[Path(p) for p in sys.argv[3:]])
    else:run(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
