"""Single-prefill timing test, with outcome-blind exchange and same-cache controls."""
import copy,json,sys,time
from pathlib import Path
import numpy as np
import torch
from pilot import batch,network,tokenizer
from period import cycle,record,apply
# The shared model loader prepends lab and boundary, which also have collect and analyze.
sys.path.insert(0,str(Path(__file__).resolve().parent))
from source.collect import edit,seeds
from loop import cloneit
from isolate import read
from worlds import episodes,episode,instructions
from parity_score import score

def assignments():
    out=[]
    for i,(name,_,_,_,_,first) in enumerate(episodes):
        _,c,_,d,_,_=episodes[(i+3)%16]
        _,_,p,_,q,_=episodes[(i+9)%16]
        out.append((name,c,p,d,q,first))
    return out

def control(cache,swapped,kind,seed,off):
    # The odd rows are artificial copies bearing the target key displacement.
    # Reuse the exact head-wise controls in collect.py. No other prefill.
    take=torch.arange(4).repeat_interleave(2)
    both=cloneit(cache,take)
    for a,b in zip(both.layers,swapped.layers,strict=True):
        if hasattr(a,'keys'):a.keys[1::2].copy_(b.keys)
    edit(both,kind,seed,off)
    result=cloneit(both,torch.arange(0,8,2))
    for t,c,z in zip(result.layers,cache.layers,swapped.layers,strict=True):
        if hasattr(t,'keys'):
            assert torch.equal(c.values,t.values)
            torch.testing.assert_close((t.keys-c.keys).norm(dim=-1),(z.keys-c.keys).norm(dim=-1),
                                       rtol=1e-5,atol=2e-5)
    return result

@torch.inference_mode()
def collect(m,root,mode):
    assert mode in ('screen','full')
    dest=Path(root)/m
    dest.mkdir(exist_ok=mode=='full',parents=True)
    t=tokenizer(m)
    bank=[episode(t,m,e,instructions[m]) for e in assignments()]
    _,p=batch(m,[orders[0] for orders,_,_ in bank])
    _,f=batch(m,[orders[0]+q for orders,qs,_ in bank for q in qs])
    k=p['input_ids'].size(1)
    assert p['attention_mask'].all() and (f['attention_mask'].sum(1)>k+2).all()
    assert torch.equal(p['input_ids'].repeat_interleave(10,0),f['input_ids'][:,:k])
    pair=network(m,True)
    net,head=pair
    assert getattr(net.config,'final_logit_softcapping',None) is None
    out=[]
    start=time.monotonic()
    for off in range(0,16,4):
        data={key:v[off:off+4] for key,v in p.items()}
        emb=net.embed_tokens(data['input_ids'])
        idx,same=[torch.from_numpy(np.stack(a)) for a in zip(*(cycle(x) for x in emb))]
        rec=record(net,m,data)
        clean=rec[0]
        changed=apply(net,rec,idx,same,'all')
        for i in range(4):
            orders,qs,ids=bank[off+i]
            out.append(dict(prompt=orders[0],stems=qs,ids=ids.tolist(),index=idx[i].tolist()))
        # Exactly the same association batch geometry for the control and screen invocations.
        groups=[]
        for first,stop in ([(0,6),(6,10)] if mode=='screen' else [(0,6)]):
            n=stop-first
            take=torch.arange(4).repeat_interleave(n)
            rows=(off+take)*10+torch.arange(first,stop).repeat(4)
            full={key:v[rows] for key,v in f.items()}
            def begin(prefix):
                return net(input_ids=full['input_ids'][:,k:k+2],attention_mask=full['attention_mask'][:,:k+2],
                           cache=cloneit(prefix,take),use_cache=True).cache
            def finish(early,late):
                state=copy.deepcopy(early)
                for dst,src in zip(state.layers,late.layers,strict=True):
                    if not hasattr(dst,'keys'):continue
                    assert dst.keys.shape[2]==k+2 and torch.equal(dst.values[:,:,:k],src.values[take])
                    dst.keys[:,:,:k].copy_(src.keys[take])
                z=read(pair,full,state,k+2)
                assert np.isfinite(z).all()
                return z.reshape(4,n,-1)
            base=begin(clean)
            initial=finish(base,clean)
            if mode=='screen':
                if off==0:
                    # Check the complete first episode against an independent, untouched full pass.
                    a={key:v[:n] for key,v in full.items()}
                    x=net(**a,use_cache=False).last_hidden_state
                    ref=head(x[torch.arange(n),a['attention_mask'].sum(1)-1]).numpy()
                    np.testing.assert_allclose(ref,initial[0],rtol=0,atol=.001)
                    assert np.array_equal(ref.argmax(1),initial[0].argmax(1))
                arms=[('period',0)]
            else:
                ref=np.load(dest/f'period-{off}.npy',mmap_mode='r')[:,:6,0]
                assert np.array_equal(ref,initial)
                assert np.array_equal(ref.argmax(2),initial.argmax(2))
                arms=[(kind,s) for kind in ['gauss','units'] for s in seeds]
            for kind,s in arms:
                pert=control(clean,changed,kind,s,off) if s else changed
                active=begin(pert)
                cells=[finish(active,clean),finish(base,pert),finish(active,pert)]
                if not s:cells.insert(0,initial)
                label=kind+str(s) if s else kind
                if mode=='screen':
                    groups.append(np.stack(cells,axis=2))
                else:
                    np.save(dest/f'{label}-{off}',np.stack(cells,axis=2))
                del cells,active,pert
                print(m,mode,off,first,label,round(time.monotonic()-start,1),flush=True)
        if mode=='screen':np.save(dest/f'period-{off}',np.concatenate(groups,axis=1))
        del groups
        del base,changed,rec,clean
    if mode=='screen':(dest/'bank.json').write_text(json.dumps(out))
    else:assert json.loads((dest/'bank.json').read_text())==out

if __name__=='__main__':
    m,folder,dest,mode=sys.argv[1:]
    if mode=='full':
        saved=json.loads((Path(dest)/f'{m}.parity-screen.json').read_text())
        assert saved['summary']['eligible']
    collect(m,folder,mode)
    score(m,folder,dest,mode)
