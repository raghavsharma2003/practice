"""Full-forward reference for timing diagnostic. Never use cached states here."""
from pathlib import Path
import sys, json, numpy as np, torch
from engine import network,forward,softmax,Cone,h2
from bank import bank
def interval_from_topics(x):
    grouped=x.reshape(12,4).mean(1)
    draws=np.random.default_rng(71319).integers(12,size=(20000,12))
    return [x.mean(),*np.quantile(grouped[draws].mean(1),[.025,.975])]

@torch.inference_mode()
def verify(m,folder,out):
    pair=network(m,True)
    _,b=bank(m)
    folder=Path(folder)/m
    discrepancies={'clean':[],'pulse':[]}
    carry=[]
    for off in range(0,96,32):
        def read(k):return np.load(folder/f'{k}-{off}.npy',mmap_mode='r')
        base,early=read('base'),read('early')
        a={k:v[off:off+32] for k,v in b.items()}
        last=torch.arange(a['input_ids'].size(1))[None,:]==a['attention_mask'].sum(1,True)-1
        full=forward(pair,a)
        treated=forward(pair,a,'phasic',.20,(1/3,5/6),17,last)
        for name,new in [('clean',full),('pulse',treated)]:
            old=read(name)
            for j,(x,y) in enumerate(zip(old,new,strict=True)):
                ref=softmax(base[j].astype(float))
                def floor(z):return h2(ref,Cone(z).nearest(ref))
                discrepancies[name].append([float(np.max(np.abs(x-y))),
                      int(x.argmax()!=y.argmax()),float(floor(x)-floor(y))])
                if name=='clean':carry.append(floor(y)-floor(early[j]))
        print(m,off,flush=True)
    x=np.array(carry).reshape(-1,2)
    summary=dict(carry_full=interval_from_topics(x[:,0]-x[:,1]))
    for name,records in discrepancies.items():
        err,flip,gap=np.array(records).T
        summary[name]=dict(max_logit=err.max(),argmax=int(flip.sum()),max_floor=abs(gap).max())
    obj=dict(summary=summary,carry=carry,checks=discrepancies)
    print(summary)
    (Path(out)/f'{m}.validation.json').write_text(json.dumps(obj,indent=1,sort_keys=True)+'\n')
if __name__=='__main__':verify(*sys.argv[1:])
