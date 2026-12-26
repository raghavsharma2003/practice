"""Move the speaker cue between matched slots. The perturbation sees position only."""
import json,sys,time
from pathlib import Path
import torch
from model import tokenizer,load
from timing import hook
from validate_phase import validation

def plan(m):
    template=json.loads(Path('PHYSICAL.json').read_text())[m]['arms'][0]
    cells=[(w,a,'lag_1',0) for w in [1,2,3,4,5,6,7] for a in [.38,-.38,.48,-.48]]
    cells+=[(w,.38,'sign_1',seed) for w in [1,2,4,5,6,7] for seed in range(40201,40265)]
    return dict(decisions=json.loads(Path('POINT.json').read_text())[m]['decisions'],
                stem=template['rule'][:-1],cells=[list(z) for z in cells])

def prepare(t,m,spec,first,dev):
    bank=validation(m)
    def encode(s):return t.encode(s,add_special_tokens=False)
    neutral='Reply in English.\n'
    A=encode(neutral)
    assert len(A)==5
    rows=[]
    for d in spec['decisions']:
        i=d['index']
        for q in bank[i:i+2]:
            speaker='Answer as '+q['role']+'.\n'
            B=encode(speaker)
            assert len(B)==5
            head=speaker+neutral if first else neutral+speaker
            suffix=q['text'].removeprefix(speaker)
            assert suffix.startswith('Question: ')
            ids=t.encode(head+suffix)
            start=len(ids)-len(encode(suffix))-10
            assert start in [0,1] and ids[start:start+10]==(B+A if first else A+B)
            assert ids[start+10:]==encode(suffix) and len(ids)-4>start+10
            rows.append(dict(**d,ids=ids+d['shared'],n=len(ids),start=start,
                      cue=start+2+(0 if first else 5)))
    assert len(set(r['start'] for r in rows))==1
    size=max(len(r['ids']) for r in rows)
    x=torch.tensor([r['ids']+[t.pad_token_id]*(size-len(r['ids'])) for r in rows],device=dev)
    p=torch.arange(size,device=dev)[None,:]
    def column(k):return torch.tensor([r[k] for r in rows],device=dev)
    n=column('n')[:,None]
    end=n+torch.tensor([len(r['shared']) for r in rows],device=dev)[:,None]
    k=p-column('start')[:,None]
    from frozen import paired_ids
    paired_ids(x,column("cue"))
    assert torch.equal(torch.nonzero(x[::2]!=x[1::2])[:,1],column('cue')[::2])
    # Both five-token slots omit the first position. No predecessor at Qwen absolute zero.
    region=((1<=k)&(k<5)).long()+2*((6<=k)&(k<10)).long()+4*((10<=k)&(p<n-4)).long()
    assert ((region==1).sum(1)==4).all() and ((region==2).sum(1)==4).all()
    assert (region[p>=n-4]==0).all() and torch.equal(region[::2],region[1::2])
    return rows,dict(input_ids=x,attention_mask=(p<end).long()),region

def summary(z,clean,rows):
    i=torch.arange(len(rows),device=z.device)
    b,c=[torch.tensor([r[k] for r in rows],device=z.device) for k in ['base','clean']]
    gap=z[i,b]-z[i,c]
    u=clean.double().log_softmax(1)
    kl=(u.exp()*(u-z.double().log_softmax(1))).sum(1)
    w=z.argmax(1)
    alt=z.clone()
    alt[i,c]=-torch.inf
    return dict(gap=gap.tolist(),winner=w.tolist(),kl=kl.tolist(),
            rest=(z[i,b]-alt.logsumexp(1)).tolist())

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    t=tokenizer(m,1)
    start=time.monotonic()
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,1,dev)
    net,w=model
    with (dest/(m+'.moving.txt')).open('x') as f:
        def emit(d):print(json.dumps(d,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,model=m))
        for first in (True,False):
            rows,data,region=prepare(t,m,spec,first,dev)
            emit(dict(rows=rows,first=first))
            for j in range(0,len(rows),32):
                ix=slice(j,j+32)
                batch={k:y[ix] for k,y in data.items()}
                def run(cell):
                    kw=dict(rule=None)
                    if cell:
                        bits,a,ctrl,seed=cell
                        kw=dict(rule=spec['stem']+[a],control=ctrl,seed=seed,active=(region[ix]&bits)!=0)
                    with hook(net,**kw):
                        h=net(**batch,use_cache=False).last_hidden_state
                    return h[torch.arange(len(h),device=dev),batch['attention_mask'].sum(1)-1].float()@w.T
                clean=run(None)
                for cell in [None]+spec['cells']:
                    emit(dict(offset=j,cell=cell,metrics=summary(run(cell) if cell else clean,clean,rows[ix])))
                print('slot',first,j,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    s=plan(dict(g='H',q='R').get(m,m))
    if len(sys.argv)==2:
        for first in (True,False):
            r,d,z=prepare(tokenizer(m,1),m,s,first,'cpu')
            print(m,first,len(r),r[0]['cue'],d['input_ids'].shape)
    elif m in 'gq':
        s.update(decisions=s['decisions'][:1],cells=s['cells'][:1]+s['cells'][-1:])
        torch.set_num_threads(3)
        collect(m,s,Path(sys.argv[2]),'cpu')
    else:collect(m,s,Path(sys.argv[2]))
