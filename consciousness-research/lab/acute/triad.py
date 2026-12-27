"""Generate independently by assigned role. Cross-score the same visible prefixes."""
from pathlib import Path
from collections import Counter
import sys,json,time
import torch
import numpy as np
from model import load,tokenizer
from frozen import direction,hook
from physical import Ledger,teacher,distance,assign,blocks
from rowdose import select
from items import prompt

SEEDS=(80231,80232,80233)
NAMES=[('Ben','Peter'),('John','James'),('Alex','Sam'),('Mary','Anna'),('Alice','Jane'),('Robin','Kate')]
CONTROLS=('sign_1','local_1','lag_8')

def protocol(m,seed):
    assert seed in SEEDS
    large={'g':'H','q':'R'}.get(m,m)
    arm=json.loads(Path('BROAD.json').read_text())[large]['arms'][0]
    assert arm['rule'][-1]==.38 and arm['withdraw']==4 and arm['window']=='both'
    s=dict(seed=seed,arms=[arm]+[dict(arm,control=kind,seed=seed) for kind in CONTROLS],
           length=16,steps=8,score=12,width=128,ceiling=1.8,refine=10,repeat=2)
    if m in 'gq':s.update(steps=2,score=3,length=4,refine=1)
    return s

def questions():
    seen=set()
    for j in range(1,4):
        x=[v.split('\t') for v in Path(f'triad{j}.tsv').read_text(encoding='ascii').splitlines()]
        assert len(x)==128 and list(Counter(k for k,q in x).values())==[8]*16
        for i,(k,q) in enumerate(x):
            assert q not in seen and x[(i//8)*8][0]==k and q.endswith('?')
            seen.add(q)
            yield str(j)+'/'+k,q

def panel(m,t):
    items=[]
    for index,(topic,q) in enumerate(questions()):
        if m in 'gq' and index==1:break
        opening=['I','Well, I'][index%2]
        names=NAMES[index%6][::(-1 if index//6%2 else 1)]
        roles=['yourself',*names]
        texts=[prompt(m,'plain',r,q,opening) for r in roles]
        ids=list(map(t.encode,texts))
        pos,=[i for i,col in enumerate(zip(*ids,strict=True)) if len(set(col))>1]
        assert len({x[pos] for x in ids})==3 and pos<len(ids[0])-4
        for text,x,r in zip(texts,ids,roles,strict=True):
            assert t.decode([x[pos]]).strip()==r
            items.append(dict(index=index,topic=topic,question=q,opening=opening,text=text,n=len(x),role=r,role_pos=pos))
    return items

class Three(Ledger):
    def start(self):
        # Same left padding, relative clock, and withdrawal as frozen.State.
        # The three roles form a unit. No role transplant or assignment intervention.
        net,w=self.model
        clock=self.at[None,:self.end]+self.lengths[:,None]-self.end
        mask=clock>=0
        ids=self.buffer.gather(1,clock.clamp_min(0)).masked_fill(~mask,self.t.pad_token_id)
        for j in [1,2]:
            assert torch.equal(mask[::3],mask[j::3])
            assert ((ids[::3]!=ids[j::3]).sum(1)==1).all()
        kwargs=dict(rule=None)
        if self.arm:
            arm=self.arm
            active=(clock>0)&(clock<self.lengths[:,None]-arm['withdraw'])
            kwargs=dict(rule=arm['rule'],control=direction(arm),seed=arm['seed'],active=active,clock=clock)
        with hook(net,**kwargs):
            result=net(input_ids=ids,attention_mask=mask.long(),position_ids=clock.clamp_min(0),use_cache=True)
        h=result.last_hidden_state[:,-1].contiguous()
        self.ref[False]=result.cache
        self.prefix=mask.long()
        return h.float()@w.T,h

    def audit(self,n):
        assert self.n==[n,0] and not torch.stack(self.error[0]).any()

def uniforms(seed,start,n,rep,length):
    return np.array([np.random.default_rng([seed,i//3,i%3,rep,9853]).random(length)
                     for i in range(start,start+n)])

def draw(b,z,u):
    cache=b.branch(False)
    prefix=b.prefix
    ids,traces=[],[]
    for j,a in enumerate(u.T):
        if j:
            prefix=torch.cat((prefix,torch.ones_like(prefix[:,:1])),1)
            z,_=b.append(cache,ids[-1].contiguous(),prefix)
        lp=z.double().log_softmax(1)
        cdf=lp.exp().cumsum(1)
        v=torch.searchsorted(cdf,a[:,None].contiguous(),right=True)
        assert torch.equal(v[:,0],(cdf<=a[:,None]).sum(1)) and (v<z.shape[1]).all()
        lo=cdf.gather(1,(v-1).clamp_min(0)).masked_fill(v==0,0.)
        hi=cdf.gather(1,v)
        assert (lo[:,0]<=a).all() and (hi[:,0]>a).all()
        traces.append(torch.cat((lo,hi,lp.gather(1,v)),1))
        ids.append(v)
    return torch.cat(ids,1),torch.stack(traces,1)

def cross(b,h,ids):
    # Every score is computed on the clean prompt by the same teacher routine.
    w=b.model[1]
    out=[]
    for i in range(3):
        target=ids[i::3].repeat_interleave(3,0)
        v=teacher(b,h,target[:,:-1].contiguous())
        ll=[]
        for x,ix in zip(v.flatten(0,1).split(48),target.flatten().split(48),strict=True):
            p=(x.float()@w.T).double().log_softmax(1)
            ll.append(p.gather(1,ix[:,None]))
        out.append(torch.cat(ll).view(-1,3,ids.shape[1]))
    return torch.stack(out,1) # question, source, scorer, token

@torch.inference_mode()
def collect(m,seed,dest):
    s=protocol(m,seed)
    dev='cpu' if m in 'gq' else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t=tokenizer(m,1)
    rows=panel(m,t)
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/f'{m}.triad.txt').open('x') as f:
        def write(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        write(dict(spec=s,model=m,rows=rows))
        for sl in blocks(rows):
            n=len(rows[sl])
            coins=[torch.tensor(uniforms(seed,sl.start,n,r,s['length']),device=dev) for r in range(s['repeat'])]
            def init(arm):
                b=Three(model,m,rows[sl],t,dev,arm,s['width'])
                return b,*b.start()
            def dist(b,h):
                return distance(model[1],ref,teacher(b,h,forced)).cpu().numpy()
            for j,arm in enumerate([None,*s['arms']]):
                if j>1:
                    def observe(a):
                        b,_,h=init(assign(arm,np.repeat(a,3).tolist()))
                        means=dist(b,h).reshape(n//3,-1).mean(1)
                        b.audit(1)
                        write(dict(amount=a.tolist(),means=means.tolist()))
                        return means
                    a,_=select(dose,observe,s['ceiling'],s['refine'])
                    arm=assign(arm,np.repeat(a,3).tolist())
                b,z,h=init(arm)
                if j==0:
                    clean,h0=b,h
                    greedy=clean.story(z.argmax(1),s['steps'])['ids']
                    write(dict(greedy=greedy))
                    forced=torch.tensor(greedy,device=dev)[:,:-1].contiguous()
                    ref=teacher(clean,h,forced)
                    kl=np.zeros((n,s['steps']))
                else:kl=dist(b,h)
                if j==1:dose=kl.reshape(n//3,-1).mean(1)
                trials=[]
                for u in coins:
                    ids,trace=draw(b,z,u)
                    ll=cross(clean,h0,ids[:,:s['score']].contiguous())
                    trials.append(dict(ids=ids.tolist(),trace=trace.tolist(),lp=ll.tolist()))
                if j:b.audit(1+s['repeat'])
                clean.audit(2+s['repeat']*(1+3*(j+1)))
                write(dict(arm=arm,offset=sl.start,kl=kl.tolist(),trials=trials))
                print('triad',sl.start,j,round(time.monotonic()-start,2),flush=True)
                del b,z,h
            del clean,h0,ref
        write(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        r=panel(m,tokenizer(m,1))
        print(m,len(r),max(x['n'] for x in r),protocol(m,SEEDS[0]))
    else:collect(m,int(sys.argv[2]),Path(sys.argv[3]))
