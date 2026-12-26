import torch,sys
from model import load,inputs
from ability import tasks,check,report,scores
from operators import delta
from measure import scale,Gauge

def unit():
    torch.manual_seed(612)
    y=torch.randn(6,19,192)
    for name in ['lag','trace3','trace8','common','mix','clip','damp','tonic']:
        assert torch.allclose(delta(y,name)[:,:9],delta(y[:,:9],name))
    c,b,z=torch.randn(3,8,331)
    g=Gauge(b,c)
    for x in [c,c*.125,c*2]:
        assert (g.stats(x)['gain']==0).all()
    for d in [.03,.15]:
        new,a=scale(c,z,d)
        assert (g.stats(new)['kl']-d).abs().max()<1e-6
        assert (g.stats(new)['gain']<=g.bound-g.start+1e-8).all()
    print('OK time direction, temperature and dose',flush=True)

@torch.no_grad()
def local(m):
    model=load(m,1,'cpu')
    for fmt in ['plain','chat']:
        r=list(tasks(m,fmt,early="--early" in sys.argv))
        t,b,eq=inputs(m,r,'cpu')
        check(t,r)
        for swap in [False,True]:
            z=report(model,m,b,r,swap=swap)
            a=scores(z,r,swap)
            print(fmt,swap,[(i,sum(x==y for x,y in zip(a['answer'][i:i+24],a['win'][i:i+24]))) for i in range(0,len(z),24)],flush=True)
            print([[t.decode([j]) for j in a['win'][i:i+6]] for i in range(0,len(z),24)],flush=True)
if __name__=='__main__':
    unit()
    for m in sys.argv[1:]:
        if m!="--early":local(m)
