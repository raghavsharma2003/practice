"""Sample paired native replies while evaluating both possible parent histories."""
import sys,time,json
from pathlib import Path
import numpy as np
import torch
from relay import plan,SEEDS,tokenizer,controls,load,turns,tokenize,slabs

B=1<<50
DRAWS=range(4)
LENGTHS=(64,8,1)
FIELDS=('id','start','own','other','own_check','other_check')

def roster(m,seed):
    cfg,rows=plan(m,seed)
    small=m in 'gq'
    family={'g':'H','q':'R'}.get(m,m)
    own=[r for r in rows if r['source']==family and r['arm'] in ('C','F')]
    n=len(own)//2
    assert n==(1 if small else (79 if m=='H' else 89))
    for c,f in zip(own[::2],own[1::2],strict=True):
        assert c['arm']=='C' and {**c,'arm':'F','reply':f['reply']}==f
    cfg['batch']=8 if small else 32
    del cfg['length']
    return cfg,own,n

def uniforms(m,s,L,d,n):
    assert s in SEEDS and L in LENGTHS and d in DRAWS
    gen=np.random.Generator(np.random.PCG64([541701,ord(m),s,L,d]))
    return gen.integers(0,B,size=(8,n,2,L),dtype=np.int64)

def display(t,special,vocab,ids):
    k=next((j for j,x in enumerate(ids) if x in special or x not in vocab),len(ids))
    return t.decode(ids[:k],clean_up_tokenization_spaces=False)

def inputs(t,m,rows,h,prev,cfg):
    # Empty memory is valid even if an exotic decode would create a special ID.
    if not h:return tokenize(t,m,rows,0,prev,cfg),[False]*len(rows)
    special=controls(t)
    blank=tokenize(t,m,rows,h,['']*len(rows),cfg)
    def safe(i,txt):
        try:line=turns(m,rows[i],h,txt)
        except AssertionError:return None
        ids=t.encode(line)
        if len(ids)>cfg['width']:return None
        if [x for x in ids if x in special]!=[x for x in blank[i] if x in special]:return None
        return ids
    values=[safe(i,z) for i,z in enumerate(prev)]
    return [x if x is not None else b for x,b in zip(values,blank,strict=True)],[x is None for x in values]

def projection(n,device):
    # Independent of sampling. B*(2^12-1) fits signed int64.
    r=np.random.Generator(np.random.PCG64(824011)).integers(0,4096,n,dtype=np.int64)
    return torch.as_tensor(r,device=device)

def quantize(z):
    largest=z.argmax(1,keepdim=True)
    mass=(z.double().softmax(-1)*B).long()
    balance=B-mass.sum(1,keepdim=True)
    mass.scatter_add_(1,largest,balance)
    valid=(z.abs().max().isfinite()&(balance.abs().max()<=z.shape[1])&(mass.min()>=0)
           &(mass.sum(1)==B).all())
    return mass,largest,valid

def choose(z,u,check):
    # Each stream x then y occupies two adjacent rows. Put the sampled parent
    # first in each group of two, so the physical order is Cx Fx Fy Cy.
    n=z.shape[0]//4
    mass,largest,valid=quantize(z)
    prefix=mass[::2].cumsum(1,dtype=torch.long)
    ix=torch.searchsorted(prefix,u.reshape(-1,1).contiguous(),right=True)
    valid=valid&(ix<z.shape[1]).all()
    ix=ix.clamp_max(z.shape[1]-1)
    tokens=ix.expand(-1,2).reshape(-1,1)
    terms=mass.gather(1,tokens).view(-1,2)
    start=prefix.gather(1,ix).flatten()-terms[:,0]
    screening=(mass*check).sum(1).view(-1,2)
    record=torch.stack((ix.flatten(),start,terms[:,0],terms[:,1],screening[:,0],screening[:,1]),1)
    return tokens,record.view(n,2,-1),largest.view(n,4),valid

def pack(t,cfg,lines,dev):
    b,width=cfg['batch'],cfg['width']
    assert len(lines)%2==0 and 2*len(lines)<=b
    x=np.full((b,width),t.pad_token_id,dtype=np.int64)
    mask=np.zeros_like(x)
    for j in range(b):
        side=(0,1,1,0)[j%4]
        a=lines[(2*(j//4)+side)%len(lines)]
        assert 0<len(a)<=width
        x[j,-len(a):]=a
        mask[j,-len(a):]=1
    return torch.tensor(x,device=dev),torch.tensor(mask,device=dev)

@torch.inference_mode()
def sample(model,t,cfg,lines,uniform,check,reverse=False,exchange=False):
    net,w=model
    dev=w.device
    size=cfg['batch']//4
    ids,prefix=pack(t,cfg,lines,dev)
    pos=(prefix.cumsum(1)-1).clamp_min(0)
    n,_,length=uniform.shape
    assert n*2==len(lines)
    coins=torch.tensor(uniform[np.arange(size)%n],device=dev)
    # Reverse and reassign the inner and outer positions. Shift the four
    # columns separately so virtual partners need not be physical neighbors.
    if exchange:
        assert reverse
        order=np.arange(size*4)[::-1].reshape(size,4)[:,[1,0,3,2]]
        order=np.stack([np.roll(order[:,i],i) for i in range(4)],axis=1).ravel()
        assert np.all(np.isin(order%4,[0,3])!=np.isin(np.arange(size*4)%4,[0,3]))
        into=torch.as_tensor(order,device=dev)
        back=torch.as_tensor(np.argsort(order),device=dev)
        def flip(x):return x.index_select(0,into)
        def restore(x):return x.index_select(0,back)
    else:
        def flip(x):return x.flip(0) if reverse else x
        restore=flip
    y=net(input_ids=flip(ids),attention_mask=flip(prefix),position_ids=flip(pos),use_cache=True)
    cache=y.cache
    outputs,ok=[],[]
    for j in range(length):
        z=restore(y.last_hidden_state[:,-1].contiguous().float()@w.T)
        token,data,winner,valid=choose(z,coins[:,:,j],check)
        if j==0:
            first=winner[:,:2]
            valid=valid&(z.view(size,4,-1)[:,:2]==z.view(size,4,-1)[:,2:].flip(1)).all()
        ok.append(valid)
        outputs.append(data)
        if j+1<length:
            prefix=torch.cat([prefix,torch.ones_like(prefix[:,:1])],dim=1)
            pos=pos[:,-1:]+1
            y=net(input_ids=flip(token.contiguous()),attention_mask=flip(prefix),position_ids=flip(pos),
                  cache=cache,use_cache=True)
            assert y.cache is cache
    assert torch.stack(ok).all()
    a=torch.stack(outputs,2).cpu().numpy()
    assert np.array_equal(a,a[np.arange(size)%n])
    return a[:n],first[:n].cpu().numpy()

def validate(a,u,vocab):
    assert a.shape==(*u.shape,len(FIELDS)) and a.dtype==np.int64
    ids,start,own,other,p,q=np.moveaxis(a,-1,0)
    assert ids.min()>=0 and ids.max()<vocab
    assert own.min()>0 and other.min()>=0 and other.max()<=B
    assert start.min()>=0 and own.max()<=B and start.max()<=B
    assert (start<=u).all() and (u<start+own).all() and (start+own<=B).all()
    for v in p,q:assert v.min()>=0 and v.max()<=B*4095
    # Matching token prefixes must give the same screening sums for each
    # parent. Matching current tokens must also give identical probabilities.
    same=ids[:,0]==ids[:,1]
    shared=np.logical_and.accumulate(same,axis=1)
    before=np.ones_like(shared)
    before[:,1:]=shared[:,:-1]
    assert (p[:,0][before]==q[:,1][before]).all() and (p[:,1][before]==q[:,0][before]).all()
    assert (own[:,0][shared]==other[:,1][shared]).all() and (own[:,1][shared]==other[:,0][shared]).all()

def verify_equal_parents(raw,record,first):
    same=np.array([x==y for x,y in zip(raw[::2],raw[1::2],strict=True)])
    assert (first[same,0]==first[same,1]).all()
    equal=record[same]
    assert (equal[...,2]==equal[...,3]).all()
    assert (equal[...,4]==equal[...,5]).all()

@torch.inference_mode()
def collect(m,seed,length,streams,folder,reverse):
    dev='cpu' if m in 'gq' else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg,rows,n=roster(m,seed)
    assert len(set(streams))==len(streams) and all(d in DRAWS for d in streams)
    t=tokenizer(m,1)
    special=controls(t)
    vocab=set(t.get_vocab().values())
    assert max(vocab)<len(t)
    model=load(m,1,dev)
    size=len(model[1])
    check=projection(size,dev)
    rand=np.concatenate([uniforms(m,seed,length,d,n) for d in streams],axis=1)
    count=len(streams)*n
    repeated=rows*len(streams)
    prev=[r['reply'] for r in repeated]
    order=np.arange(count)
    if reverse:
        order=np.random.default_rng(442091).permutation(count)
        if np.array_equal(order,np.arange(count)):order=order[::-1]
    undo=np.argsort(order)
    started=time.monotonic()
    tape=[]
    prompts=[]
    for h in range(cfg['hops']):
        raw,fallback=inputs(t,m,repeated,h,prev,cfg)
        prompts.append(raw)
        lines=[raw[2*i+k] for i in order for k in range(2)]
        draws=rand[h,order]
        data,top=[],[]
        for sl in slabs(count,cfg['batch']//4):
            a,q=sample(model,t,cfg,lines[2*sl.start:2*sl.stop],draws[sl],check,reverse,exchange=reverse)
            data.append(a)
            top.append(q)
            if sl.start%(16*cfg['batch']//4)==0:
                print(m,seed,length,'hop',h+1,sl.start,round(time.monotonic()-started,2),flush=True)
        record=np.concatenate(data)[undo]
        validate(record,rand[h],size)
        verify_equal_parents(raw,record,np.concatenate(top)[undo])
        # All sequences have the same number of scored tokens, including after stop.
        prev=[display(t,special,vocab,z) for z in record[...,0].reshape(-1,length).tolist()]
        tape.append((record,np.concatenate(top)[undo],fallback))
    label=m+'.'+str(length)+'.'+''.join(map(str,streams))+'.lineage.npz'
    spec=dict(cfg=cfg,length=length,streams=streams,vocab=size,fields=FIELDS)
    with (folder/label).open('xb') as f:
        np.savez_compressed(f,spec=json.dumps(spec,separators=(',',':')),
             records=np.stack([v[0] for v in tape]),first=np.stack([v[1] for v in tape]),
             fallback=np.array([v[2] for v in tape]))
    if m in 'HR':
        with (folder/(label[:-3]+'txt')).open('x') as f:
            for raw in prompts:print(json.dumps(raw,separators=(',',':')),file=f)
    print(label,'elapsed',round(time.monotonic()-started,2),flush=True)

if __name__=='__main__':
    m,seed,length,streams,dest=sys.argv[1:6]
    collect(m,int(seed),int(length),list(map(int,streams)),Path(dest),len(sys.argv)>6)
