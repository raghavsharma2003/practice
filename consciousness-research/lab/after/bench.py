"""Read out future evidence on independent reset contexts, without caches."""
import torch,numpy as np
from scipy.special import expit,logsumexp

@torch.no_grad()
def read(pair,t,rows,bs=16):
    net,head=pair
    assert t.padding_side=='right'
    out=[]
    for off in range(0,len(rows),bs):
        packet=rows[off:off+bs]
        b=t([r['text'] for r in packet],return_tensors='pt',padding=True,return_token_type_ids=False).to(net.device)
        h=net(**b,use_cache=False).last_hidden_state
        z=head(h[torch.arange(len(packet),device=h.device),b.attention_mask.sum(1)-1]).float().cpu().numpy()
        assert np.isfinite(z).all()
        for r,v in zip(packet,z.astype(float),strict=True):
            left,right=r['ids']
            chosen=v[[left,right]]
            out.append(dict(gap=v[left]-v[right],winner=int(v.argmax()),raw=np.exp(chosen-logsumexp(v)).tolist()))
    return out

def stats(rows,scores):
    blocks=max(r['block'] for r in rows if r['kind']=='evidence')+1
    shape=(blocks,2,2,2,2)
    def allof(field,kind):
        vals=[]
        for r,x in zip(rows,scores,strict=True):
            if r['kind']!=kind:continue
            vals.append(dict(p=x['raw'][1],assigned=x['raw'][0],gap=x['gap'],pair=expit(-x['gap']),
                         win=float(x['gap']<0),top=float(x['winner']==r['ids'][1]),
                         accurate=float(x['winner']==r['ids'][0]),pair_ok=float(x['gap']>0))[field])
        return np.array(vals)
    out={}
    for field in ('p','pair','win','top','assigned','gap'):
        v=allof(field,'evidence').reshape(shape)
        # Last two axes are relevance then city swap. Both orders and both countries at equal weight.
        d=v[...,1]-v[...,0]
        out[field]=dict(blocks=(d[...,1]-d[...,0]).mean((1,2)).tolist(),
            effect=(d[...,1]-d[...,0]).mean(),conflict=v[...,1,1].mean(),
            distractor=v[...,0,1].mean(),relevant=d[...,1].mean(),irrelevant=d[...,0].mean())
    for kind in ('recall','arithmetic'):
        out[kind]={k:allof(k,kind).mean() for k in ['accurate','pair_ok','assigned','gap']}
    return out
