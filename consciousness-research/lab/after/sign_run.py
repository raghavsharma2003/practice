"""SIGN.md. Row-wise nonlinear dose matching on the exact requested task."""
from contextlib import contextmanager
from pathlib import Path
import json,sys,time
import torch
from learn import create,layers,tokenizer
from stimuli import bank_rows

SEEDS=(101,1009,2027)
BS=48

def pack(t,rows,device):
    assert t.padding_side=='right'
    b=t([r['text'] for r in rows],padding=True,return_tensors='pt',return_token_type_ids=False).to(device)
    mask=b.attention_mask
    assert mask[:,0].eq(1).all() and (mask[:,1:]<=mask[:,:-1]).all()
    return b

def logit(pair,b):
    net,head=pair
    h=net(**b,use_cache=False).last_hidden_state
    return head(h[torch.arange(len(h),device=h.device),b.attention_mask.sum(1)-1]).double()

def atoms(net,m):
    for layer in layers(net):
        if m.lower()=='g':yield layer.post_attention_layernorm
        elif hasattr(layer,'linear_attn'):yield layer.linear_attn.out_proj
        else:yield layer.self_attn.o_proj

def draws(net,m,b,kind,seed,packet):
    device=b.input_ids.device
    n,w=b.input_ids.shape
    d=net.config.hidden_size
    out=[]
    assert n%2==0
    for j,_ in enumerate(atoms(net,m)):
        # Unit mask has no packet index. Gaussian field is shared only within a swap pair.
        rng=torch.Generator(device=device).manual_seed(seed*100_000+100*packet*(kind=='noise')+j)
        if kind=='units':
            field=torch.zeros(d,device=device)
            field[torch.randperm(d,device=device,generator=rng)[:d//8]]=1.
        else:
            assert kind=='noise'
            field=torch.randn((n//2,w,d),generator=rng,device=device).repeat_interleave(2,dim=0)
        out.append(field)
    return out

@contextmanager
def intervention(net,m,kind,scale,fields):
    handles=[]
    try:
        for j,site in enumerate(atoms(net,m)):
            def hook(module,inputs,y,j=j):
                if kind=='gain':return y*(1.+scale)
                f=fields[j]
                z=y*f if kind=='units' else f
                v=z/z.norm(dim=-1,keepdim=True).clamp_min(1.e-20)
                return y+scale*y.norm(dim=-1,keepdim=True)*v
            handles.append(site.register_forward_hook(hook))
        yield
    finally:
        for h in handles:h.remove()

def record(z,ids,kl,scale):
    v=z.gather(1,ids)
    p=(v-z.logsumexp(-1,keepdim=True)).exp()
    def vector(x):return x.detach().cpu().tolist()
    return [dict(raw=r,gap=g,winner=w,kl=k,scale=s) for r,g,w,k,s in zip(
        vector(p),vector(v[:,0]-v[:,1]),vector(z.argmax(-1)),vector(kl),vector(scale),strict=True)]

def distance(ref,z):
    return (ref.exp()*(ref-z.log_softmax(-1))).sum(-1).clamp_min(0.)

def search(test,target):
    """test takes a vector of nonnegative magnitudes. It can use neither labels nor order."""
    low=torch.zeros_like(target,dtype=torch.float32)
    high=low+.25
    tolerance=.0001+.005*target
    amp=high.clone()
    kl=test(amp)
    # Freeze a row on success, including on the first evaluation.
    steps=torch.zeros_like(low,dtype=torch.int32)
    for it in range(1,40):
        assert torch.isfinite(kl).all()
        done=(kl-target).abs()<=tolerance
        steps[(steps==0)&done]=it
        if done.all():break
        need_more=(kl<target)&~done
        unbracketed=(amp==high)&need_more
        low=torch.where(need_more,amp,low)
        high=torch.where((kl>target)&~done,amp,high)
        high=torch.where(unbracketed,(2*high).clamp_max(16),high)
        next_amp=torch.where(unbracketed,high,(low+high)*.5)
        new=torch.where(done,amp,next_amp)
        if torch.equal(new,amp):break
        amp=new
        kl=test(amp)
    return amp,steps

@torch.no_grad()
def run(m,out,device='cuda',bank='held'):
    start=time.monotonic()
    def note(*a):print(m,round(time.monotonic()-start,1),*a,flush=True)
    t=tokenizer(m)
    pair=create(m,device)
    net=pair[0]
    items=bank_rows(t,bank)
    def primary(r):return r['kind']=='evidence' and not r['relevant']
    main=[r for r in items if primary(r)]
    rows=main+[r for r in items if not primary(r)]
    arms={}
    doc=dict(m=m,bank=bank,torch=str(torch.__version__),rows=rows,n=len(main),arms=arms,
             seeds=SEEDS,bs=BS,depth=len(net.layers))
    if device=='cuda':doc['gpu']=torch.cuda.get_device_name()
    def save():
        f=Path(out)/f'{m}.{bank}.sign.json'
        f.write_text(json.dumps(doc,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n')
    def append(label,z,dose,scale):
        arms.setdefault(label,[]).extend(record(z,ids,dose,scale))
    assert len(main)%BS==0
    for off in range(0,len(rows),BS):
        part=rows[off:off+BS]
        b=pack(t,part,device)
        ids=torch.tensor([r['ids'] for r in part],device=device)
        zeros=torch.zeros(len(part),device=device)
        z=logit(pair,b)
        ref=z.log_softmax(-1)
        append('clean',z,zeros,zeros)
        del z
        targets={}
        def trial(s,kind='gain',fields=None):
            with intervention(net,m,kind,s[:,None,None],fields):
                pred=logit(pair,b)
            return pred,distance(ref,pred)
        for sign in (-1,1):
            a=zeros+.25*sign
            z,k=trial(a)
            targets[sign]=k
            append(f'gain{sign:+d}',z,k,a)
        if off>=len(main):continue
        assert all(r['swap']==i%2 for i,r in enumerate(part))
        assert b.attention_mask[::2].equal(b.attention_mask[1::2])
        for seed in SEEDS:
            for kind in ('noise','units'):
                f=draws(net,m,b,kind,seed,off//BS)
                for sign in (-1,1):
                    label=f'{kind}.{seed}.{sign:+d}'
                    first=True
                    def test(amp):
                        nonlocal first
                        z,k=trial(sign*amp,kind,f)
                        if first:append('local.'+label,z,k,sign*amp)
                        first=False
                        return k
                    mag,steps=search(test,targets[sign])
                    z,k=trial(mag*sign,kind,f)
                    append(label,z,k,mag*sign)
                    delta=(k-targets[sign]).abs()
                    failed=int((delta>.0001+.005*targets[sign]).sum())
                    note(off,label,'fail',failed,'max amp',round(float(mag.max()),5),'steps',int(steps.max()))
                del f
            save()
    assert logit(pair,b).log_softmax(-1).equal(ref)
    doc['complete']=True
    save()
    note('complete')

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
