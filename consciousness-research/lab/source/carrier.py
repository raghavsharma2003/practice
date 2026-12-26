"""Disentangle the new tokens' attention and recurrent memory. Follow CARRIER.md."""
import sys,copy,json,time
from pathlib import Path
import numpy as np
from scipy.special import expit
import torch
from pilot import network,batch,tokenizer
from loop import cloneit
from isolate import read
from worlds import episode,episodes,instructions

def combine(clean,exposed,prefix,components):
    # 'clean' has the correct original memory. Never transfer a prefix K or V.
    result=copy.deepcopy(clean)
    count=0
    for dst,src in zip(result.layers,exposed.layers,strict=True):
        if hasattr(dst,'keys'):
            assert dst.keys.size(2)==prefix+2 and not hasattr(dst,'recurrent_states')
            assert torch.equal(dst.values[:,:,:prefix],src.values[:,:,:prefix])
            if 'K' in components:dst.keys[:,:,prefix:].copy_(src.keys[:,:,prefix:])
            if 'V' in components:dst.values[:,:,prefix:].copy_(src.values[:,:,prefix:])
        elif set(components).intersection('RCM'):
            for code,attr in [('C','conv_states'),('M','recurrent_states')]:
                if 'R' not in components and code not in components:continue
                state=getattr(src,attr)
                assert isinstance(state,dict) and any(isinstance(v,torch.Tensor) and v.numel()>0 for v in state.values())
                setattr(dst,attr,copy.deepcopy(state))
                count+=1
    if set(components).intersection('RCM'):assert count>0
    return result

def summary(gaps):
    x={k:expit(-np.array(g)) for k,g in gaps.items()}
    result={}
    idx=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(a):
        v=a.mean(axis=1)
        return [v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
    result.update({k:interval(v) for k,v in x.items()})
    if 'M' in x:
        result['M_minus_C']=interval(x['M']-x['C'])
        return result
    result['V_minus_K']=interval(x['V']-x['K'])
    result['all_minus_V']=interval(x.get('KVR',x['KV'])-x['V'])
    if 'R' in x:result['R_minus_KV']=interval(x['R']-x['KV'])
    return result

@torch.inference_mode()
def run(m,path,mode='carrier'):
    assert mode=='carrier' or (mode=='split' and m=='q')
    start=time.monotonic()
    prior=json.loads((Path(path)/f'{m}.timing.json').read_text())['gaps']
    t=tokenizer(m)
    packets=[episode(t,m,e,instructions[m]) for e in episodes]
    _,p=batch(m,[s for orders,_,_ in packets for s in orders])
    _,f=batch(m,[orders[0]+q for orders,queries,_ in packets for q in queries[:6]])
    k=p['input_ids'].size(1)
    assert p['attention_mask'].all() and (f['attention_mask'].sum(1)>k+2).all()
    assert torch.equal(p['input_ids'][::2].repeat_interleave(6,0),f['input_ids'][:,:k])
    pair=network(m,True)
    net=pair[0]
    arms=['clean','K','V','KV']+(['R','VR','KR','KVR'] if m=='q' else [])
    if mode=='split':arms=['C','M','R']
    scores={a:[] for a in arms}
    for off in range(0,16,4):
        inputs={key:v[2*off:2*(off+4)] for key,v in p.items()}
        orig=net(**inputs,use_cache=True).cache
        ix=2*torch.arange(4).repeat_interleave(6)
        full={key:v[6*off:6*(off+4)] for key,v in f.items()}
        def past(arm):
            state=cloneit(orig,ix,{'keys':ix+arm})
            return net(input_ids=full['input_ids'][:,k:k+2],attention_mask=full['attention_mask'][:,:k+2],
                    cache=state,use_cache=True).cache
        clean,exposed=past(0),past(1)
        ids=np.stack([a[:6] for _,_,a in packets[off:off+4]]).reshape(-1,2)
        for a in arms:
            cache=combine(clean,exposed,k,a)
            z=read(pair,full,cache,k+2)
            u,v=z[np.arange(len(ids))[:,None],ids].astype(float).T
            scores[a].extend((u-v).reshape(4,6).tolist())
            del cache
        del orig,clean,exposed
        print(m,off,round(time.monotonic()-start,1),flush=True)
    if mode=='split':
        rows=json.loads((Path(path)/'q.carrier.json').read_text())['gaps']
        np.testing.assert_allclose(rows['R'],scores['R'],rtol=0,atol=1e-5)
    for new,old in ([] if mode=='split' else [('clean','00'),(arms[-1],'10')]):
        err=np.max(np.abs(np.array(scores[new])-prior[old]))
        assert err<.001 and np.array_equal(np.sign(scores[new]),np.sign(prior[old])),err
    result=summary(scores)
    print(m,result)
    (Path(path)/f'{m}.{mode}.json').write_text(json.dumps(dict(summary=result,gaps=scores),
               allow_nan=False,sort_keys=True,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
