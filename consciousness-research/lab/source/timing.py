"""Two read periods. At the split overwrite just the original history K, no other states."""
import copy,sys,time,json
from pathlib import Path
import torch,numpy as np
from scipy.special import expit
from pilot import network,batch,tokenizer
from loop import cloneit
from isolate import read
from worlds import episode,episodes,instructions

def evaluate(arms):
    rng=np.random.default_rng(17712)
    ix=rng.integers(16,size=(20000,16))
    def summarize(x):
        v=x.mean(1)
        return [v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])]
    W={k:expit(-np.array(v)) for k,v in arms.items()}
    diffs={'late_vs_early':W['01']-W['10'],'carry':W['10']-W['00'],
           'interaction':W['11']-W['10']-W['01']+W['00']}
    return {k:summarize(v) for k,v in {**W,**diffs}.items()}

@torch.inference_mode()
def go(m,scratch,out):
    t=tokenizer(m)
    source=Path(scratch)/m
    st=time.monotonic()
    packets=[episode(t,m,e,instructions[m]) for e in episodes]
    _,prefix=batch(m,[p for orders,_,_ in packets for p in orders])
    _,f=batch(m,[orders[0]+q for orders,qs,_ in packets for q in qs[:6]])
    k=prefix['input_ids'].shape[1]
    assert prefix['attention_mask'].all() and (f['attention_mask'].sum(1)>k+2).all()
    assert torch.equal(prefix['input_ids'][::2].repeat_interleave(6,0),f['input_ids'][:,:k])
    pair=network(m,True)
    net=pair[0]
    arms={a+b:[] for a in '01' for b in '01'}
    err={a:[] for a in ['00','11']}
    for off in range(0,16,4):
        orig=net(**{k:v[2*off:2*(off+4)] for k,v in prefix.items()},use_cache=True).cache
        ix=2*torch.arange(4).repeat_interleave(6)
        full={key:v[off*6:(off+4)*6] for key,v in f.items()}
        ids=np.stack([a[:6] for _,_,a in packets[off:off+4]]).reshape(-1,2)
        for a in (0,1):
            x=cloneit(orig,ix,{'keys':ix+a})
            tmp=net(input_ids=full['input_ids'][:,k:k+2],attention_mask=full['attention_mask'][:,:k+2],
                    cache=x,use_cache=True).cache
            for b in (0,1):
                name=str(a)+str(b)
                tmp2=copy.deepcopy(tmp)
                for i,layer in enumerate(tmp2.layers):
                    if not hasattr(layer,'keys'):continue
                    assert layer.keys.shape[2]==k+2
                    layer.keys[:,:,:k].copy_(orig.layers[i].keys[ix+b])
                z=read(pair,full,tmp2,k+2)
                u,v=z[np.arange(len(ids))[:,None],ids].astype(float).T
                arms[name].extend((u-v).reshape(4,6).tolist())
                if a==b:
                    key=['clean','keys'][a]
                    expected=np.load(source/f'{key}-{off}.npy',mmap_mode='r')[:,:6].reshape(len(ids),-1)
                    err[name].append(float(np.max(abs(z-expected))))
                    assert err[name][-1]<.01
                    assert np.array_equal(z.argmax(1),expected.argmax(1))
                    assert np.array_equal(u>v,expected[np.arange(len(ids)),ids[:,0]]>expected[np.arange(len(ids)),ids[:,1]])
                del tmp2
            del tmp,x
        del orig
        print(m,off,round(time.monotonic()-st,1),flush=True)
    summary=evaluate(arms)
    print(m,summary)
    (Path(out)/f'{m}.timing.json').write_text(json.dumps(dict(summary=summary,gaps=arms,err=err),
            indent=1,allow_nan=False,sort_keys=True)+'\n')
if __name__=='__main__':go(*sys.argv[1:])
