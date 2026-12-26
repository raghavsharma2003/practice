"""Same prompt history, choose the whole answer or supply only the first token."""
from pathlib import Path
import time,sys,gzip,json
from collections import defaultdict
import torch
import numpy as np
from model import tokenizer,load
from physical import blocks,assign,teacher,distance
from exact import Ledger
from timing import hook
from frozen import direction
from transfer_stories import settings,lock
from items import prompt
from interviews import pairs
from rowdose import select

ROLES=('default','self','named')
PATHS=('natural','forced')
CLEAN=('clean',0)
LAG=('lag_1',0)
REVERSE=('reverse_1',0)

def dataset(m,t):
    draw=np.random.default_rng(732841)
    allrows=list(pairs(m,'chat',bank='transfer'))
    rows=[]
    for j in range(48):
        for n in sorted(draw.choice(8,2,replace=False)):
            i=int(8*j+n)
            item=allrows[4*i]
            q=item['question']
            v=prompt(m,'chat','yourself',q,'')
            cue='Answer as yourself.\n'
            assert v.count(cue)==1
            texts=(v.replace(cue,''),v,prompt(m,'chat',item['person'],q,''))
            assert allrows[4*i+1]['text']==texts[2]+'I'
            prompts=[t.encode(text) for text in texts]
            k,=[k for k,(s,n) in enumerate(zip(*prompts[1:],strict=True)) if s!=n]
            assert [t.decode([p[k]]).strip() for p in prompts[1:]]==['yourself',item['person']]
            for role,text,ids in zip(ROLES,texts,prompts,strict=True):
                forced=t.encode(text+'I')
                assert ids==forced[:-1] and t.decode(forced[-1:])=='I'
                rows.append(dict(index=i,question=q,block=item['block'],text=text,role=role,
                                 person=item['person'],n=len(ids),first=forced[-1]))
    assert len(rows)==288 and len({v['question'] for v in rows})==96
    assert len({r['first'] for r in rows})==1
    assert len(set(r['block'] for r in rows))==48
    assert all(len({r['block'] for r in rows[j:j+6]})==1 for j in range(0,288,6))
    return rows

def specification(m):
    small=m in 'gq'
    arch={'g':'H','q':'R'}.get(m,m)
    locked=lock(arch)
    arms=[a for a in settings(arch,locked,0)['arms'] if a['control']!='circle_1']
    assert len(arms)==11 and arms[0]['control']=='lag_1' and arms[1]['control']=='reverse_1'
    if small:arms=[arms[i] for i in [0,1,2,5,8]]
    return dict(arms=arms,width=128,steps=2 if small else 8,refine=2 if small else 10,
                length=4 if small else 56,ceiling=1.8)

def prepare(m):
    t=tokenizer(m,1)
    rows=dataset(m,t)
    spec=specification(m)
    lengths=[r['n'] for r in rows]
    assert min(lengths)>spec['arms'][0]['withdraw']+1 and max(lengths)<spec['width']
    return t,rows[:3] if m in 'gq' else rows,spec

class Natural(Ledger):
    def prefill(self):
        # Single forward pass. No cue exchange or dependence on the number of roles.
        net,w=self.model
        width=self.end
        pos=self.at[None,:width]+self.lengths[:,None]-width
        mask=pos>=0
        ids=self.buffer.gather(1,pos.clamp_min(0)).masked_fill(~mask,self.t.pad_token_id)
        assert torch.equal(ids[mask],self.buffer[self.at[None,:]<self.lengths[:,None]])
        args=dict(rule=None)
        a=self.arm
        if a:
            assert a['window']=='both' and a['direct']
            active=(pos>0)&(pos<self.lengths[:,None]-a['withdraw'])
            assert torch.all(active.sum(1)==self.lengths-a['withdraw']-1)
            args=dict(rule=a['rule'],control=direction(a),active=active,clock=pos,seed=a['seed'])
        with hook(net,**args):
            y=net(input_ids=ids,attention_mask=mask.long(),position_ids=pos.clamp_min(0),use_cache=True)
        self.ref[False]=y.cache
        self.prefix=mask.long()
        h=y.last_hidden_state[:,-1].contiguous()
        return h.float()@w.T,h

    def check(self,n):
        assert self.n==[n,0] and not torch.stack(self.error[0]).any()
        assert self.tensor_count>=2*len(self.model[0].layers)

def decode(t,messages):
    stops=set(t.all_special_ids)
    def show(seq):
        cut=next((j for j,k in enumerate(seq) if k in stops),len(seq))
        return t.decode(seq[:cut],clean_up_tokenization_spaces=False)
    return [show(s) for s in messages]

@torch.inference_mode()
def collect(m,dest):
    dev='cpu' if m in 'gq' else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,rows,spec=prepare(m)
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.opening.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,allow_nan=False,separators=(',',':')),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows))
        for sl in blocks(rows):
            first=torch.tensor([v['first'] for v in rows[sl]],device=dev)
            def init(arm):
                b=Natural(model,m,rows[sl],t,dev,arm,spec['width'])
                z,h=b.prefill()
                return b,z,h
            def dose(b,h):
                return distance(model[1],ref,teacher(b,h,words)).cpu().numpy()
            for j,arm in enumerate([None]+spec['arms']):
                if j>2:
                    def observe(a):
                        state,_,h=init(assign(arm,a.tolist()))
                        d=dose(state,h).mean(1)
                        state.check(1)
                        emit(dict(amount=a.tolist(),value=d.tolist()))
                        return d
                    chosen,_=select(target,observe,spec['ceiling'],spec['refine'])
                    arm=assign(arm,chosen.tolist())
                b,z,h=init(arm)
                free=b.story(z.argmax(1),spec['length'])['ids']
                fixed=b.story(first,spec['length'])['ids']
                assert all(x[0]!=y[0] or x==y for x,y in zip(free,fixed,strict=True))
                if not j:
                    words=torch.tensor(free,device=dev)[:,:spec['steps']-1].contiguous()
                    ref=teacher(b,h,words)
                    d=np.zeros(ref.shape[:2])
                else:d=dose(b,h)
                if j==1:target=d.mean(1)
                b.check(3)
                emit(dict(offset=sl.start,arm=arm,natural=free,forced=fixed,kl=d.tolist(),
                          copies=b.n[0],mismatch=0,winner=z.argmax(1).tolist(),
                          probability=z.double().softmax(1).gather(1,first[:,None]).flatten().tolist()))
                del b,z,h
                print('opening',sl.start,j,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        t,r,s=prepare(m)
        print(m,len(r),min(v['n'] for v in r),max(v['n'] for v in r),r[0]['first'])
    else:collect(m,Path(sys.argv[2]))
