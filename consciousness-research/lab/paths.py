"""Additional diagnostic on stored ancestral draws. No forced words after Answer:."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax
from collect import SEEDS, bank, prompt, AutoTokenizer, ROOT, load, make

def draws(tok,bt,stored):
    # Stored tokens exclude EOS. Reinsert it, then censor all laws jointly.
    eos={tok.eos_token_id,bt.eos_token_id}
    prompts=[tok.encode(prompt(q,'','qa').rstrip(),add_special_tokens=False) for q,*_ in bank()]
    for kind in ['base','chat','sham']:
        for seed in SEEDS:
            for query,path in zip(prompts,stored[f'{kind}-{seed}'],strict=True):
                if len(path)<8:
                    path=path+[(bt if kind=='base' else tok).eos_token_id]
                end=next((j+1 for j,t in enumerate(path) if t in eos),len(path))
                yield query,path[:end]

@torch.inference_mode()
def likelihood(m,kind,pairs):
    model=load(m,kind)
    out=[]
    for start in range(0,len(pairs),24):
        chunk=pairs[start:start+24]
        ids=torch.nn.utils.rnn.pad_sequence([torch.tensor(x+y[:-1]) for x,y in chunk],batch_first=True)
        # Causal mask makes right pads invisible at every gathered prediction site.
        h=model.model(input_ids=ids,use_cache=False).last_hidden_state
        coords=[(i,len(x)-1+j,j,t) for i,(x,y) in enumerate(chunk) for j,t in enumerate(y)]
        i,p,j,t=map(torch.tensor,zip(*coords))
        logits=model.lm_head(h[i,p]).double()
        scores=[]
        for a in ([1.] if kind=='base' else [1.,.9]):
            ll=torch.zeros((len(chunk),8),dtype=torch.double)
            ll[i,j]=(a*logits).log_softmax(-1)[torch.arange(len(t)),t]
            scores.append(ll.cumsum(1))
        out.append(torch.stack(scores))
    return torch.cat(out,dim=1).numpy()

def contribution(logs):
    # proposal density = (b+p+s)/3. Shared samples may be correlated.
    b,p,s=np.sqrt(3*softmax(logs,axis=0))
    return np.stack([.5*(p-b)**2,.5*(s-b)**2])

def summarize(terms):
    # two distances x three samplers x three draws x rows x horizons
    pairs=terms.reshape(2,3,3,-1,8)
    clean,sham=pairs.mean((1,2))
    n=len(clean)
    idx=np.random.default_rng(91237).integers(n,size=(20000,n))
    records=[]
    for k in range(8):
        x,y=clean[:,k],sham[:,k]
        boot=1-y[idx].sum(1)/x[idx].sum(1)
        records.append(dict(length=k+1,clean=x.mean(),sham=y.mean(),
                closure=1-y.sum()/x.sum(),interval=np.quantile(boot,[.025,.975]).tolist(),
                by_seed=(1-pairs[1,:,:, :,k].sum((0,2))/pairs[0,:,:,:,k].sum((0,2))).tolist()))
    return dict(rows=terms.tolist(),summary=records)

def main(m,src):
    tok=make(m)
    bt=AutoTokenizer.from_pretrained(ROOT/f'{m}-base')
    data=json.loads((Path(src)/f'{m}.json').read_text())
    pairs=list(draws(tok,bt,data['tokens']))
    logs=np.concatenate([likelihood(m,kind,pairs) for kind in ['base','chat']])
    assert logs.shape==(3,len(bank())*9,8)
    return summarize(contribution(logs))

if __name__=='__main__':
    output=Path(sys.argv[2])
    output.mkdir(exist_ok=True,parents=True)
    for m in ('smol','qwen'):
        result=main(m,sys.argv[1])
        print(m,result['summary'][-1],flush=True)
        (output/f'{m}-paths.json').write_text(json.dumps(result,sort_keys=True,allow_nan=False)+'\n')
