"""Use each actual prefill once and branch only by making disjoint, equality-tested copies."""
from copy import deepcopy
import torch
from timing import hook
from fork_run import cue
from rollout import strings

def tensors(x):
    if torch.is_tensor(x):
        yield x
    elif isinstance(x,(tuple,list,dict)):
        for item in (x.values() if isinstance(x,dict) else x):
            yield from tensors(item)

def paired_ids(ids,pos):
    assert len(ids)==len(pos) and len(ids)%2==0
    assert torch.equal(pos[::2],pos[1::2])
    # Require one and only one mismatch in EACH pair at its own cue location.
    assert torch.equal(torch.nonzero(ids[::2]!=ids[1::2]),
                       torch.stack([torch.arange(len(ids)//2,device=ids.device),pos[::2]],dim=1))

def direction(arm):
    # Preserve the original normalization conventions on earlier studies.
    if arm.get('direct',False):
        return {'lag_1':None,'reverse_1':'negate'}.get(arm['control'],arm['control'])
    return arm['control']

class State:
    def initialize(self,swap):
        net,w=self.model
        size=self.end
        clock=self.at[None,:size]+self.lengths[:,None]-size
        mask=clock>=0
        ids=self.buffer.gather(1,clock.clamp_min(0)).masked_fill(~mask,self.t.pad_token_id)
        pos=torch.tensor([r['role_pos'] for r in self.rows],device=self.dev)+size-self.lengths
        assert torch.equal(mask[::2],mask[1::2])
        paired_ids(ids,pos)
        kwargs=dict(rule=None)
        if self.arm is not None:
            arm=self.arm
            assert arm['rule'][2] in ('branch','gate','apart','gate/weaker','apart/weaker')
            # At relative position zero these pointwise differences are identically zero.
            active=(clock>0)&(clock<self.lengths[:,None]-arm['withdraw'])
            if arm['window']=='first':active &= clock<6
            elif arm['window']=='rest':active &= clock>=6
            else:assert arm['window']=='both'
            kwargs=dict(rule=arm['rule'],control=direction(arm),seed=arm['seed'],active=active,clock=clock)
        with cue(net,pos,swap),hook(net,**kwargs):
            result=net(input_ids=ids,attention_mask=mask.long(),position_ids=clock.clamp_min(0),use_cache=True)
        h=result.last_hidden_state[:,-1].contiguous()
        self.ref[swap]=result.cache
        self.prefix=mask.long()
        return h.float()@w.T,h

    def branch(self,swap):
        original=self.ref[swap]
        other=deepcopy(original)
        assert len(other.layers)==len(original.layers)==len(self.model[0].layers)
        errors=[]
        for a,b in zip(original.layers,other.layers,strict=True):
            assert a is not b and type(a) is type(b)
            pairs=list(zip(tensors(vars(a)),tensors(vars(b)),strict=True))
            assert pairs
            for u,v in pairs:
                assert u.shape==v.shape and u.dtype==v.dtype
                if u.numel():
                    assert u.data_ptr()!=v.data_ptr()
                    errors.append((u!=v).any())
        self.error[int(swap)].append(torch.stack(errors).any())
        self.n[int(swap)]+=1
        self.tensor_count=len(errors)
        return other

    def report(self):
        return dict(calls=self.n,maximum=[int(torch.stack(x).any()) for x in self.error],
                    layers=len(self.model[0].layers),tensors=self.tensor_count,mode='cache')

    def append(self,cache,ids,mask):
        net,w=self.model
        pos=(mask.cumsum(1)-1).clamp_min(0)[:,-ids.shape[1]:]
        y=net(input_ids=ids,attention_mask=mask,position_ids=pos,cache=cache,use_cache=True)
        assert y.cache is cache
        end=mask[:,-ids.shape[1]:].sum(1)-1
        h=y.last_hidden_state[self.ix,end].contiguous()
        return h.float()@w.T,h

    def evaluate(self,data,swap=False):
        expected=self.at[None,:]<self.lengths[:,None]
        assert torch.equal(data['input_ids'][expected],self.buffer[expected])
        assert (data['attention_mask'][expected]==1).all()
        sizes=data['attention_mask'].sum(1)-self.lengths
        if swap not in self.ref:
            assert (sizes==0).all()
            return self.initialize(swap)
        assert (sizes>0).all()
        ix=self.at[None,:int(sizes.max())]
        mask=(ix<sizes[:,None])
        suffix=data['input_ids'].gather(1,(ix+self.lengths[:,None]).clamp_max(self.width-1))
        ids=suffix.masked_fill(~mask,self.t.pad_token_id)
        return self.append(self.branch(swap),ids,torch.cat((self.prefix,mask.long()),1))

    def story(self,first,size):
        cache=self.branch(False)
        ids=[first]
        mask=self.prefix
        for _ in range(1,size):
            mask=torch.cat((mask,torch.ones_like(mask[:,:1])),1)
            z,_=self.append(cache,ids[-1][:,None].contiguous(),mask)
            ids.append(z.argmax(1))
        output=torch.stack(ids,1).tolist()
        return dict(ids=output,text=strings(self.t,output))
