import torch
from timing import mask_change
from point import prepare,summarize,tokenizer,Gauge
from point_plan import conditions,arms
import json
from pathlib import Path
from point_stats import summary

torch.manual_seed(3858)
for m,s in json.loads(Path('POINT.json').read_text()).items():
    assert s['conditions']==list(conditions()) and s['arms']==list(arms())
    t=tokenizer(m,1)
    rows,batch=prepare(m,t,s,'cpu')
    tr,u=prepare(m,tokenizer(m,0),s,'cpu')
    assert rows==tr and all(torch.equal(u[k],v) for k,v in batch.items())
    for r,seq in zip(rows,batch['input_ids']):
        assert not set(r['shared'])&set(t.all_special_ids)
        assert min(r['n']-6,r['n']-4)>=14
        assert t.decode(seq[:6]).count('Answer as')==1
        assert '?' not in t.decode(seq[:6])
    print('PASS',m,'rows',len(rows),'minimum silent tail after first six',min(r['n']-6 for r in rows))

d=torch.randn(6,30,1024)
d[d<.5]=0
current=torch.randn_like(d)
for g in ('local','reverse','sign','circle'):
    for p in ('1','8'):
        def masked(x,fn):return mask_change(x,19501,7,0,fn+'_'+p,current[:,:x.shape[1]])
        z=masked(d,g)
        if g=='circle':
            assert torch.allclose((z*current).sum(-1),(masked(d,'lag')*current).sum(-1),atol=5e-5)
            for a in (.26,.48):
                assert torch.allclose((current+a*z).norm(dim=-1),
                                      (current+a*masked(d,'lag')).norm(dim=-1))
        assert torch.equal(z!=0,masked(d,'lag')!=0)
        assert torch.allclose(masked(d[:,:8],g),z[:,:8])
        assert torch.allclose(z.norm(dim=-1),d.norm(dim=-1),rtol=1e-4)
c,b=torch.tensor([0,0]),torch.tensor([1,1])
x=torch.zeros(2,256)
x[0,0]=x[1,1]=1.
y=x.clone()
y[0,0]=0
y[0,1]=1
g=Gauge(y,x)
s=summarize(g,x,c,b,None)
z=summarize(g,y,c,b,None)
r=summary(dict(rows=[dict(base=1,clean=0)]*2,clean=s),dict(raw=z,arm={},cell={}),"raw")
assert r['flip']==1 and r['flip_name']==0 and r['gain']>0 and r['gain_name']==0.
print('PASS sparse support, norm, prefix, known shift and role symmetry checks')

# A global winner penalty passes the pair-only flip. It cannot pass the remaining-odds check.
x=torch.tensor([[0.,-.1,-.05,-4],[2.,0.,-1.,-5.]],dtype=torch.float64)
y=torch.tensor([[-1.3,0.,-.1,-4],[2.,0.,-1.,-5.]],dtype=torch.float64)
extra=(-torch.arange(32,dtype=x.dtype)-50.).repeat(2,1)
x,y=[torch.cat([v,extra],1) for v in (x,y)]
g=Gauge(y,x)
z=x.clone()
z[:,0]-=1.25
s=summarize(g,x,c,b,None)
for amt in (None,.15):
    w=summarize(g,z,c,b,amt)
    r=summary(dict(rows=[dict(base=1,clean=0)]*2,clean=s),dict(raw=w,arm={},cell={}),"raw")
    assert r['flip']==1 and r['gain']>.1 and r['gain_name']==0
    assert r['hit']==0 and abs(r['rest'])<1e-6 and abs(r['decoy'])<1.e-6
print('PASS winner penalty rejected, raw and .15')
for part in ('1','8'):
    lag=mask_change(-current,19501,7,0,'lag_'+part)
    assert torch.equal(lag,mask_change(-current,19501,7,0,'circle_'+part,current))
print('PASS randomizing the direction at fixed radial projection leaves pure damping unchanged')

# Moving pad columns to the left does not move the perturbation clock.
for group in ('lag','sign','reverse','local','circle'):
    shift=7
    fn=group+'_8'
    left=lambda x:torch.nn.functional.pad(x,(0,0,shift,0))
    clock=(torch.arange(shift+d.shape[1])-shift)[None,:].expand(d.shape[0],-1)
    x=mask_change(d,19501,7,0,fn,current)
    y=mask_change(left(d),19501,7,0,fn,left(current),clock)
    assert torch.equal(x,y[:,shift:])
print('PASS original channel and Gaussian draws under left padding')
