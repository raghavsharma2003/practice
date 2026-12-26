"""Cross stored attention keys/values at the speaker with all remaining traces of the role."""
import json,sys,time
from pathlib import Path
import torch
from model import tokenizer,load
from exact import Ledger
from frozen import tensors
from branches import build
from interviews import pairs
from keygrid import compile_grid,evaluate

def setup(m):
    orig=json.loads(Path('BROAD.json').read_text())[dict(g='H',q='R').get(m,m)]
    spec=dict(indices=orig['indices'],arms=[None]+orig['arms'][:2],length=40,tail=4,width=128)
    assert [a['control'] for a in orig['arms'][:2]]==['lag_1','reverse_1']
    if m in 'gq':
        spec.update(indices=[4,8],length=3,arms=spec['arms'][:2])
    t=tokenizer(m,1)
    rows=build(m,t,spec['indices'],list(pairs(m)))
    assert len({r['question'] for r in rows})*2==len(rows)
    assert all(r['n']>r['role_pos']+4 for r in rows)
    return t,spec,rows

def exchange(cache,where,n):
    # Change the already computed K,V at precisely one time. Hybrid recurrence is left untouched.
    ix=torch.arange(len(where),device=where.device)
    assert torch.equal(where,where[ix^1]) and int(where.min())>0 and int(where.max())<n
    layers=[]
    for j,layer in enumerate(cache.layers):
        if type(layer).__name__=='LinearAttentionLayer':continue
        assert type(layer).__name__ in ('DynamicLayer','DynamicSlidingWindowLayer'),type(layer)
        for value in (layer.keys,layer.values):
            assert value.ndim==4 and value.shape[0]==len(where) and value.shape[2]==n
            value[ix,:,where,:]=value[ix^1,:,where,:]
        layers.append(j)
    assert layers
    return layers

def check_exchange(original,edited,where,mode):
    # Build expected full arrays with independent masks. Include every recurrent/auxiliary tensor.
    direct=[]
    for old,new in zip(original.layers,edited.layers,strict=True):
        for v,w in zip(tensors(vars(old)),tensors(vars(new)),strict=True):
            if any(v is getattr(old,k,None) for k in ('keys','values')):
                keep=torch.arange(v.shape[2],device=v.device)[None,:]!=where[:,None]
                paired=v.reshape(len(v)//2,2,*v.shape[1:]).flip(1).reshape_as(v)
                target=torch.where(keep[:,None,:,None],v,paired)
                direct.append((target!=v).flatten(1).any(1))
                assert torch.equal(w,target if mode=='exchange' else v)
            else:assert torch.equal(w,v)
    assert torch.stack(direct).any(0).all()

def run(b,tail,grid,length):
    full=b.lengths
    suffix=b.buffer.gather(1,(full-tail)[:,None]+b.at[None,:tail])
    assert torch.equal(suffix[::2],suffix[1::2])
    # Save an intact one-pass comparison, then compute the prefix once up to the last edited token.
    intact,_=b.initialize(False)
    b.lengths=full-tail
    b.end-=tail
    where=torch.tensor([r['role_pos'] for r in b.rows],device=b.dev)+b.end-b.lengths
    if b.arm:
        assert b.arm['withdraw']==tail
        b.arm=dict(b.arm,withdraw=0)
    b.initialize(False)
    original,mask=b.ref[False],b.prefix
    out=dict(intact=intact.argmax(1).tolist(),where=where.tolist())
    for mode in ('same','exchange'):
        b.ref[False],b.prefix=original,mask
        x=b.branch(False)
        if mode=='exchange':
            layers=exchange(x,where,b.end)
            assert len(layers)==(len(x.layers)//4 if b.m in 'qR' else len(x.layers))
            out['layers']=layers
        check_exchange(original,x,where,mode)
        live=torch.cat((mask,torch.ones_like(suffix)),1)
        z,_=b.append(x,suffix,live)
        b.ref[False],b.prefix=x,live
        if mode=='same':
            out['tv']=(.5*(z.softmax(-1)-intact.softmax(-1)).abs().sum(1)).tolist()
        out[mode]=dict(story=b.story(z.argmax(1),length),puzzle=evaluate(b,grid))
    assert b.n==[4+2*len(grid),0] and not torch.stack(b.error[0]).any()
    out['audit']=dict(calls=b.n,errors=int(torch.stack(b.error[0]).any()),tensors=b.tensor_count)
    return out

@torch.inference_mode()
def collect(m,root):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,spec,rows=setup(m)
    dev='cpu' if m in 'gq' else 'cuda'
    model=load(m,1,dev)
    start=time.monotonic()
    with (root/(m+'.binding.txt')).open('x') as f:
        def emit(v):print(json.dumps(v,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows))
        for i in range(0,len(rows),48):
            part=rows[i:i+48]
            grid=compile_grid(t,part)
            for j,arm in enumerate(spec['arms']):
                b=Ledger(model,m,part,t,dev,arm,spec['width'])
                result=run(b,spec['tail'],grid,spec['length'])
                emit(dict(offset=i,arm=arm,**result))
                print(i,j,'seconds',round(time.monotonic()-start,2),flush=True)
                del b
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        t,spec,rows=setup(m)
        grid=compile_grid(t,rows)
        print(m,len(rows),max(max(map(len,p['tail'])) for p in grid))
    else:collect(m,Path(sys.argv[2]))
