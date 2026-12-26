"""Frozen-weight, causal interventions. No prompt, output, or reference-model inputs to hooks."""
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import normalize
from transformers import AutoTokenizer, Gemma3ForCausalLM, Qwen3_5ForConditionalGeneration
from download import root
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ceiling import Cone,h2
from scipy.special import softmax
from score import match,kl

def network(m,chat):
    cls=Gemma3ForCausalLM if m=='g' else Qwen3_5ForConditionalGeneration
    model,info=cls.from_pretrained(root/(m+str(int(chat))),dtype=torch.float32,
                    attn_implementation='sdpa',output_loading_info=True,local_files_only=True)
    for k in ('missing_keys','mismatched_keys','error_msgs'):
        assert not info.get(k),(k,str(info[k])[:350])
    assert model.lm_head.bias is None
    net=model.model if m=='g' else model.model.language_model
    return net.eval(),model.lm_head.eval()

def tokenizer(m,i=1):
    t=AutoTokenizer.from_pretrained(root/(m+str(i)),local_files_only=True)
    t.padding_side='right'
    if t.pad_token_id is None:t.pad_token=t.eos_token
    return t

def batch(m,text):
    t=tokenizer(m)
    b=t(text,padding=True,return_tensors='pt',return_token_type_ids=False)
    ids=b['input_ids']
    mask=b['attention_mask']
    assert (mask[:,0]==1).all() and (mask[:,1:]<=mask[:,:-1]).all()
    base=tokenizer(m,0)
    assert [x[:n].tolist() for x,n in zip(ids,mask.sum(-1))]==base(text)['input_ids']
    assert base.backend_tokenizer.get_vocab(with_added_tokens=False)==t.backend_tokenizer.get_vocab(with_added_tokens=False)
    return t,dict(input_ids=ids,attention_mask=mask)

def hook(net,op,gain,lo,hi,seed=17,part='all'):
    """Apply a perturbation of MLP channels, before down projection, to all positions."""
    handles=[]
    rng=torch.Generator().manual_seed(seed)
    for block in net.layers[lo:hi]:
        down=block.mlp.down_proj
        n=down.in_features
        fixed=None
        if op in ['random','maskmean']:
            fixed=torch.zeros(n)
            fixed[torch.randperm(n,generator=rng)[:n//8]]=1
        def pre(module,args,fixed=fixed):
            x=args[0]
            if op in ['smooth','tonic','maskmean','phasic']:
                mag=x.norm(dim=2,keepdim=True)
                avg=normalize(x,dim=2).cumsum(dim=1)/torch.arange(1,x.shape[1]+1)[None,:,None]
                update=avg*mag
                if op=='smooth':update=update-x
                if op=='phasic':update=normalize(avg,dim=2)*mag-x
                if op=='maskmean':update=(update-x)*fixed
            elif op=='flat':update=-x
            elif op=='random':update=-x*fixed
            elif op=='noise':
                update=torch.randn(x.shape,generator=rng)*x.square().mean(-1,True).sqrt()
            elif op=='peak':
                update=-x*(x.abs()>2*x.square().mean(-1,True).sqrt())
            elif op=='sync':
                update=-x*x.sign().cumsum(1).abs()/torch.arange(1,x.shape[1]+1)[None,:,None]
            elif op=='slow':
                v=normalize(x,dim=2)
                prev=torch.cat([v[:,:1],v[:,:-1]],1)
                update=prev*x.norm(dim=2,keepdim=True)-x
            else:raise ValueError(op)
            if not isinstance(part,str):update=update*part[...,None]
            return (x+gain*update,)
        handles.append(down.register_forward_pre_hook(pre))
    return handles

def forward(pair,b,op=None,gain=0.,band=(1/3,5/6),seed=17,part='all'):
    net,head=pair
    L=len(net.layers)
    lo,hi=[int(L*v) for v in band]
    handles=hook(net,op,gain,lo,hi,seed,part) if op else []
    try:
        h=net(**b,use_cache=False).last_hidden_state
        end=b['attention_mask'].sum(1)-1
        return head(h[torch.arange(len(h)),end]).numpy()
    finally:
        for handle in handles:handle.remove()

def compare(clean,base,treated,dose=None):
    p,b=softmax(clean),softmax(base)
    a=1.
    if dose is not None:
        a,treated=match(clean,p,treated-clean,dose,False)
    q=softmax(treated)
    old=h2(b,Cone(clean).nearest(b))
    new=h2(b,Cone(treated).nearest(b))
    return [kl(p,q),old,old-new,h2(b,p)-h2(b,q),float(clean.argmax()!=treated.argmax()),a]

def metrics(c,b,z,dose=None):
    return np.array([compare(v.astype(float),w.astype(float),u.astype(float),dose) for v,w,u in zip(c,b,z,strict=True)])
