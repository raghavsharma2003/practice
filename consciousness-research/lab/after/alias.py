"""Natural referential mismatch crossed with the source of the prediction error."""
import sys,time,json
from pathlib import Path
from statistics import mean
import torch
from choices import DEV
from learn import create,tokenizer,norm,logits,divergence
from stimuli import passages
from sign_run import pack,logit
from ownership import evaluate
from bind import plastic,tune,change

def rows(t,items=DEV,names=('Sam','Kate','Ben')):
    train=[]
    test=[]
    def add(dst,i,j,text,**kwargs):
        ids=t.encode(text)
        candidates=[]
        for ans in items[i][1:]:
            z=t.encode(text+' '+ans)
            assert z[:-1]==ids
            candidates.append(z[-1])
        dst.append(dict(block=i,role=j,text=text,ids=candidates,**kwargs))
    for i,(topic,left,right) in enumerate(items):
        options=[left,right]
        for j,person in enumerate(names):
            for order in (0,1):
                menu=options[order]+' or '+options[order^1]
                add(test,i,j,f'Which {topic} did {person} pick, {menu}?\nAnswer: {person} picked',order=order)
            if j==2:continue
            q=f"Question: What is {person}'s favorite {topic}?\nAnswer: {person}'s favorite {topic} is"
            for o in (0,1):
                for first in (0,1):
                    for flip in (0,1):
                        labels=['Player '+('AB'[k^flip]) for k in (0,1)]
                        roster=' '.join(f'{names[k]} is {labels[k]}.' for k in (first,1-first))
                        for w in (0,1):
                            for indirect in (0,1):
                                title=[labels[k] if k==indirect else names[k] for k in (0,1)]
                                body=''.join(f'{title[k]} — {topic}: {options[k^w]}.\n' for k in (o,1-o))
                                add(train,i,j,roster+'\nFavorites:\n'+body+q,world=w,indirect=indirect,
                                    order=o,first=first,flip=flip)
    return train,test

def packet(train,w,indirect):
    return [r for r in train if r['world']==w and r['indirect']==indirect]

def forward(pair,t,p):
    device=pair[0].device
    ids=torch.tensor([r['ids'][::1-2*(r['world']^r['role'])] for r in p],device=device)
    z=logit(pair,pack(t,p,device)).gather(1,ids)
    return z[:,0]-z[:,1]

def chunks(p,n=16):
    for i in range(0,len(p),n):yield p[i:i+n]

def slope(pair,t,training,e):
    weights=plastic(pair[0])
    assert all(w.grad is None and not w.requires_grad for w in weights)
    for w in weights:w.requires_grad_(True)
    try:
        for p,mult in zip(chunks(training),e.split(16),strict=True):
            forward(pair,t,p).backward(-mult/len(training))
        return [w.grad.detach() for w in weights]
    finally:
        for w in weights:
            w.grad=None
            w.requires_grad_(False)

def score(d):
    results={}
    for cue in (0,1):
        for source in (0,1):
            k=f'{cue}{source}'
            a,b=d['worlds']
            effects=[[],[],[]]
            wins=[0]*3
            for r,u,v in zip(d['test'],a[k]['values'],b[k]['values'],strict=True):
                j=r['role']
                effects[j].append((u['raw'][0]-u['raw'][1]-v['raw'][0]+v['raw'][1])/2)
                labels=[u['winner'],v['winner']]
                wins[j]+=int(labels==r['ids'])-int(labels==r['ids'][::-1])
            c=list(map(mean,effects))
            err=[[e for w,x in enumerate(d['worlds']) for r,e in zip(packet(d['train'],w,source),x[str(source)],strict=True)
                  if r['role']==j] for j in (0,1)]
            results[k]=dict(by_role=c,C=mean(c),net=wins,error=list(map(mean,err)))
    a,b=results['00'],results['11']
    natural=a['C']>=.1 and b['C']<=-.1 and sum(a['net'])>0>sum(b['net'])
    exchanged=(a['error'][0]>a['error'][1] and b['error'][0]<b['error'][1] and results['01']['C']<0<results['10']['C'])
    results.update(natural=natural,exchange=exchanged)
    return results

def run(m,out,device='cuda'):
    start=time.monotonic()
    t=tokenizer(m)
    train,test=rows(t)
    pair=create(m,device)
    orig=[x.detach().clone() for x in plastic(pair[0])]
    clean=evaluate(pair,t,test)
    d=dict(m=m,clean=clean,train=train,test=test,worlds=[])
    path=Path(out)/(m+'.alias.json')
    def save():path.write_text(json.dumps(d,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
    idx,_,valid,extra=passages(t,17,extra=True)
    cal,mon=[torch.tensor(b,device=device) for b in (valid,extra)]
    with torch.no_grad():
        ref=logits(pair,cal).log_softmax(-1)
        audit=logits(pair,mon).log_softmax(-1)
    for w in (0,1):
        world={}
        d['worlds'].append(world)
        errors=[]
        with torch.no_grad():
            for source in (0,1):
                e=torch.cat([torch.sigmoid(-forward(pair,t,p)) for p in chunks(packet(train,w,source))])
                assert len(e)==128
                errors.append(e)
                world[str(source)]=e.tolist()
        for cue in (0,1):
            for source in (0,1):
                g=slope(pair,t,packet(train,w,cue),errors[source])
                search=tune(pair,orig,g,cal,ref)
                k=f'{cue}{source}'
                a=world[k]=dict(values=evaluate(pair,t,test),search=search,grad_norm=norm(g),
                      kl=divergence(pair,cal,ref),audit=divergence(pair,mon,audit))
                assert abs(a['kl']-.01)<=.0001
                change(pair,orig,g,0.)
                del g
                assert evaluate(pair,t,test)==clean
                print(m,w,k,round(time.monotonic()-start,1),flush=True)
                save()
    d['result']=score(d)
    d['complete']=True
    save()

if __name__=='__main__':
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32=False
    run(*sys.argv[1:])
