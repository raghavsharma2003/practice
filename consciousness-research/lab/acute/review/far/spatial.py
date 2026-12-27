"""Run from acute with PYTHONPATH=. PAIRS=/tmp/atokens, in boundary-env."""
import json,sys,torch,numpy as np
from pathlib import Path
from types import SimpleNamespace
import tangent, timing, far, far_predict, far_stats
from point import prepare as decisions
from model import tokenizer
from exact import Ledger
from torch import nn

torch.manual_seed(45678)
torch.set_num_threads(1)
seeds=tuple(range(112001,112065))
assert seeds==far.SEEDS==far_predict.FRESH
fingerprints=set()
rngkeys=set()
def spatial(m):
    config=json.loads((Path('/tmp/atokens')/(m+'1')/'config.json').read_text())
    text=config.get('text_config',config)
    n=text['intermediate_size']
    L=text['num_hidden_layers']
    layers=range(L//3,2*L//3) if m=='H' else range(L//3)
    h=['middle','apart'] if m=='H' else ['early','branch']
    b=json.load(open('SEED_PANEL.json'))[m]
    assert b['conditions'][0]==dict(band=h[0],kind=h[1],strength=.38,window='both')
    t=tokenizer(m,1)
    r,inp=decisions(m,t,b,'cpu')
    assert len(set(q['index'] for q in r))==len(r)//2
    area=tangent.zones(r,inp).sum(0)
    for i,row in enumerate(r):
        assert (t.decode([inp['input_ids'][i,row['role_pos']].item()]).strip()=='yourself')==(i%2==0)
        assert area[i].nonzero().flatten().tolist()==list(range(row['n']-4))
    for c,cc in [('sign','sign_1'),('sparse','lag_8')]:
        _,rows,_,spec=far.prepare(m,c)
        assert spec['arms']==[dict(rule=['phase',*h,.38],control=cc,seed=s,window='both',withdraw=4) for s in seeds]
        assert len(rows)==192
        for i,row in enumerate(rows):
            j=i//2
            assert row['role']==('yourself' if i%2==0 else 'Ben Alice Peter Jane Sam Kate Alex Robin Mary James Anna John'.split()[(5*j+7)%12])
            assert row['opening']==('I' if j%2==0 else 'Well, I')
            assert row['source']=='far'+str(j//32+1)
            assert row['block']==rows[i^1]['block']==rows[i^2]['block']
        assert len(set(q['block'] for q in rows))==48
    gen=torch.Generator().manual_seed(1361)
    for j in layers:
        S,B=tangent.random_units(n,j,'cpu',tangent.OLD+seeds)
        S,B=S[:,-64:],B[:,-64:]
        assert (B.sum(0)==n//8).all() and (S.abs()==1).all() and (B==B.bool().float()).all()
        g=torch.randn(2,3,n,generator=gen)/n**.5
        d=torch.randn(2,3,n,generator=gen)/n**.5
        d[0,0]=0.
        p=tangent.predict(g,d,S,B)
        for i,s in enumerate(seeds):
            for slot,c,mask,offset in [(0,'sign_1',S[:,i],1200000000),(2,'lag_8',B[:,i],0)]:
                key=offset+s*10000+j
                assert key not in rngkeys
                rngkeys.add(key)
                fp=np.packbits((mask>0).numpy()).tobytes()
                assert fp not in fingerprints
                fingerprints.add(fp)
                trial=d*mask
                if slot==2: trial=trial*(d.norm(dim=-1,keepdim=True)/trial.norm(dim=-1,keepdim=True).clamp_min(1e-12))
                f=timing.mask_change(d,s,j,137,c)
                torch.testing.assert_close(trial,f,atol=1e-7,rtol=1e-6)
                torch.testing.assert_close((g*f).sum(-1),p[slot,:,:,i],atol=1e-6,rtol=1e-5)
    print(m,'matched all masks over rows, token slots and',len(layers),'layers, width',n,flush=True)

# Forward-mode derivative through answer path versus backward-mode forecast.
# The toy MLP attends to earlier states via a causal cumulative sum.
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj=nn.Linear(9,40,bias=False)
        self.up_proj=nn.Linear(9,40,bias=False)
        self.down_proj=nn.Linear(40,9,bias=False)
        self.act_fn=nn.SiLU()
    def forward(self,x):
        return self.down_proj(self.act_fn(self.gate_proj(x))*self.up_proj(x))
class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp=MLP()
    def forward(self,x,mask):
        return x+self.mlp(x)+.03*torch.cumsum(mask*x,1)
class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers=nn.ModuleList([Layer() for i in range(6)])
        self.embed=nn.Embedding(30,9)
    def forward(self,input_ids,attention_mask,**kwargs):
        x=self.embed(input_ids)*.5
        for l in self.layers:x=l(x,attention_mask[:,:,None])
        return SimpleNamespace(last_hidden_state=x,cache=None)
def derivative(m):
    model=Net().requires_grad_(False),torch.randn((8,9))
    t=SimpleNamespace(pad_token_id=0,encode=lambda x:x)
    lengths=[14,14,21,21]
    rows=[]
    inputs=torch.zeros(4,max(lengths),dtype=torch.long)
    for k,n in enumerate(lengths):
        if k%2==0:ids=torch.randint(1,28,(n,))
        ids[2]=28+k%2
        rows.append(dict(n=n,text=ids.tolist(),role_pos=2,base=2,clean=3))
        inputs[k,:n]=ids
    packed=dict(input_ids=inputs,attention_mask=(inputs!=0).long())
    zones=tangent.zones(rows,packed)
    layers,kind,band=([2,3],'apart','middle') if m=='H' else ([0,1],'branch','early')
    _,grad=tangent.derivative(model,m,packed,rows,layers,kind)
    expected=0.
    for j,g,d in grad:
        masks=tangent.random_units(40,j,'cpu',seeds)
        expected+=torch.einsum('grts,art->grs',tangent.predict(g,d,*masks),zones)
    true_mask=timing.mask_change
    def dual(d,*args,**kwargs):
        f=true_mask(d,*args,**kwargs)
        return torch.autograd.forward_ad.make_dual(torch.zeros_like(d),f.detach())
    # At epsilon zero, d[epsilon*perturb(x(epsilon))]/d epsilon = perturb(x(0)).
    worst=0.
    try:
        timing.mask_change=dual
        for i,s in enumerate(seeds):
            for slot,c in [(0,'sign_1'),(2,'lag_8')]:
                arm=dict(rule=['phase',band,kind,.38],control=c,seed=s,window='both',withdraw=4)
                ledger=Ledger(model,m,rows,t,'cpu',arm,width=128)
                with torch.autograd.forward_ad.dual_level():
                    z,h=ledger.initialize(False)
                    got=torch.autograd.forward_ad.unpack_dual(z[:,2]-z[:,3]).tangent
                    reference=.38*expected[slot,:,i]
                    torch.testing.assert_close(got,reference,atol=1e-6,rtol=1e-5)
                    worst=max(worst,(got-reference).abs().max().item())
    finally:timing.mask_change=true_mask
    print(m,'reverse vs forward AD through answer hooks for all seeds, maximum error',worst,flush=True)
for m in 'HR':
    spatial(m)
    derivative(m)
print('PASS, distinct masks and generator keys',len(fingerprints))
