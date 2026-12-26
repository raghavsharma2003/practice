"""When must gain change? Secondary checks as in SCOPE.md."""
from pathlib import Path
import sys,json
import numpy as np
import torch
from learn import tokenizer,create
from stimuli import bank_rows
from sign_run import pack,logit,intervention,record,distance,BS

def adjusted(t,r,mode):
    s=r['text']
    if mode=='film':s=s.replace('conference venue','film location')
    if mode=='ask':s=s.replace('capital','conference venue')
    if mode=='title':s=s.replace('Report:','Notes:')
    ids=t.encode(s)
    prefix=s.split('Question:')[0]
    bound=t.encode(prefix)
    assert ids[:len(bound)]==bound
    for w,i in zip(r['answers'],r['ids']):
        assert t.encode(s+w)==ids+[i]
    return dict(r,text=s,begin=len(bound),length=len(ids))

@torch.no_grad()
def study(pair,m,t,original,mode):
    arms={}
    wording=mode if mode in ('title','film','ask') else 'original'
    rows=[adjusted(t,r,wording) for r in original]
    for off in range(0,len(rows),BS):
        part=rows[off:off+BS]
        b=pack(t,part,pair[0].device)
        dev=b.input_ids.device
        ids=torch.tensor([r['ids'] for r in part],device=dev)
        idx=torch.arange(b.input_ids.shape[1],device=dev)[None,:]
        idx0=torch.tensor([r['begin'] for r in part],device=dev)[:,None]
        end=b.attention_mask.sum(1,keepdim=True)
        valid=idx<end
        mask=valid
        if mode=='report':mask=valid&(idx<idx0)
        elif mode=='question':mask=valid&(idx>=idx0)
        elif mode=='last':mask=valid&(idx==end-1)
        clean=logit(pair,b)
        ref=clean.log_softmax(-1)
        for sign in (0,-1,1):
            with intervention(pair[0],m,'gain',(.25*sign*mask.float())[:,:,None],None):
                z=logit(pair,b)
            if sign==0:assert z.equal(clean)
            rec=record(z,ids,distance(ref,z),torch.full((len(part),),.25*sign,device=dev))
            arms.setdefault(str(sign),[]).extend(rec)
        assert logit(pair,b).equal(clean)
    return dict(rows=rows,arms=arms)

def summary(d):
    sample=np.random.default_rng(97931).integers(0,18,(50000,18))
    def arm(k):
        a=d['arms'][str(k)]
        v=np.array([[x['raw'][1],-x['gap']] for x in a]).reshape(18,4,2,2)
        w=np.array([int(x['winner']==r['ids'][1])-int(x['winner']==r['ids'][0])
                    for x,r in zip(a,d['rows'],strict=True)])[1::2]
        return (v[:,:,1]-v[:,:,0]).mean(1),w
    high,w=arm(1);low,u=arm(-1)
    dx=high-low
    mid,_=arm(0)
    return dict(curve=[float(x[:,0].mean()) for x in [low,mid,high]],
        delta=dx.mean(0).tolist(),limits=np.quantile(dx[sample].mean(1),[.025,.975],axis=0).tolist(),
        switches=[int(sum(w-u==2)),int(sum(w-u==-2))])

def run(code,out,device='cuda'):
    m,i=code[0],int(code[1])
    t=tokenizer(m,i)
    rows=[r for r in bank_rows(t,'held') if r['kind']=='evidence' and not r['relevant']]
    assert len(rows)==144
    if i==0:
        it=tokenizer(m,1)
        assert all(t.encode(r['text']+w)==it.encode(r['text']+w) for r in rows for w in r['answers'])
    pair=create(m,device,bool(i))
    results={}
    modes=['original']
    if code in ('G1','Q1'):modes+=['report','question','last','film','ask','title']
    for mode in modes:
        v=results[mode]=study(pair,m,t,rows,mode)
        v['stats']=summary(v)
        print(code,mode,v['stats'],flush=True)
        (Path(out)/(code+'.scope.json')).write_text(json.dumps(results,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
