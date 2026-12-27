"""Independent anonymous text scoring for all three roles under a base and a chat decoder."""
from pathlib import Path
import sys,json,time
import numpy as np
import torch
from triad import panel
from model import load,release,tokenizer

FILE=Path('stranger_inputs.json')
WIDTH=96
LIMIT=64

def anonymous(dev=False):
    if dev:
        return [[0,v] for v in [' went to the party.', '’d only just met her', ' met Ann yesterday!', ' <dummy>']]
    records=json.loads(FILE.read_text())
    assert records==[list(k) for k in sorted({tuple(k) for k in records})]
    assert all(0<=k<384 and isinstance(v,str) and v for k,v in records)
    return records

def prepare(m):
    t,u=[tokenizer(m,i) for i in [1,0]]
    rows=panel(m,t)
    assert t.backend_tokenizer.get_vocab(with_added_tokens=False)==u.backend_tokenizer.get_vocab(with_added_tokens=False)
    from relay import controls
    special=controls(t)|controls(u)
    prompts=[]
    for r in rows:
        x=t.encode(r['text'])
        assert x==u.encode(r['text']) and len(x)<=WIDTH-LIMIT
        prompts.append(x)
    out=[]
    for i,suffix in anonymous(m in 'gq'):
        ps=prompts[3*i:3*i+3]
        seq=t.encode(suffix,add_special_tokens=False)
        good=(0<len(seq)<=LIMIT and not special.intersection(seq)
              and seq==u.encode(suffix,add_special_tokens=False))
        if good:
            for l,p in enumerate(ps):
                for tok in [t,u]:
                    dec=tok.decode(p+seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                    if dec!=rows[3*i+l]['text']+suffix:good=False
        out.append(dict(q=i,p=ps,s=seq if good else []))
    return out

def batches(rows,batch):
    valid=[j for j,r in enumerate(rows) if r['s']]
    if not valid:return
    for seq in [valid,valid[::-1]]:
        for off in range(0,len(seq),batch):
            ix=seq[off:off+batch]
            yield ix+[ix[-1]]*(batch-len(ix))

def pack(rows,ix):
    # Input and projected states are aligned by the position preceding each predicted ID.
    x=np.zeros((3*len(ix),WIDTH),dtype=np.int64)
    valid=np.zeros_like(x)
    score=np.zeros_like(x)
    for j,i in enumerate(ix):
        r=rows[i]
        assert r['s']
        for k,p in enumerate(r['p']):
            n=3*j+k
            seq=p+r['s']
            x[n,:len(seq)]=seq
            valid[n,:len(seq)]=1
            score[n,len(p)-1:len(seq)-1]=1
    assert (score<=valid).all() and not score[:,-1].any()
    return x,valid,score

def readout(net,w,packed,device):
    ids,mask,score=[torch.tensor(x,device=device) for x in packed]
    h=net(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
    i,j=score.nonzero(as_tuple=True)
    z=h[i,j].float()
    targets=ids[i,j+1]
    top=24 if device=='cpu' else 48
    p=[]
    for s,t in zip(z.split(top),targets.split(top),strict=True):
        v=torch.cat([s,s[-1:].expand(top-len(s),-1)])
        lp=(v@w.T).double().log_softmax(-1)
        p.append(lp[:len(s)].gather(1,t[:,None])[:,0])
    return [v.tolist() for v in torch.cat(p).cpu().split(score.sum(1).tolist())]

@torch.inference_mode()
def collect(m,dest):
    dev=m in 'gq'
    device='cpu' if dev else 'cuda'
    torch.manual_seed(193550)
    torch.backends.cuda.matmul.allow_tf32=False
    rows=prepare(m)
    t0=time.monotonic()
    batch=2 if dev else 8
    with (dest/(m+'.stranger.txt')).open('x') as f:
        def emit(r):print(json.dumps(r,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,width=WIDTH,rows=rows,batch=batch))
        for k in [0,1]:
            net,w=load(m,k,device)
            print('scoring',k,len(rows),flush=True)
            for j,ix in enumerate(batches(rows,batch)):
                vals=readout(net,w,pack(rows,ix),device)
                if dev and j==0:
                    p=rows[ix[0]]['p'][0]
                    y=rows[ix[0]]['s']
                    z=torch.tensor([p+y],device=device)
                    h=net(input_ids=z,attention_mask=torch.ones_like(z),use_cache=False).last_hidden_state
                    lp=(h[0,len(p)-1:-1].float()@w.T).double().log_softmax(-1)
                    alt=lp[torch.arange(len(y)),y].cpu().numpy()
                    err=np.max(abs(alt-vals[0]))
                    print('direct deviation',err,flush=True)
                    assert err<.5
                emit(dict(decoder=k,indices=ix,lp=vals))
                if j%64==0:print(k,j,'seconds',round(time.monotonic()-t0,1),flush=True)
            del net,w
            release()
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        r=prepare(m)
        print(m,len(r),'valid',sum(bool(t['s']) for t in r))
    else:collect(m,Path(sys.argv[2]))
