"""Check the learning equation, world marginal frequencies, and binding statistic."""
import math
import torch
from types import SimpleNamespace
from torch import nn
from test_ordinary import Model
from bind import train,plastic,tokenizer
from choices import choices
from bind_score import summarize
from collections import Counter

class Batch(dict):
    def to(self,device):return self
    def __getattr__(self,x):return self[x]

class Toy(Model):
    device='cpu'
    def forward(self,input_ids,attention_mask,use_cache):
        return super().forward(input_ids,use_cache)

def toy():
    torch.manual_seed(17)
    net=Toy().requires_grad_(False)
    head=nn.Linear(16,9,bias=False).requires_grad_(False)
    rows=[dict(text=str(i),role=i%2,ids=[2,3],world=0) for i in range(8)]
    data=torch.arange(8).reshape(8,1)
    def t(batch,**kwargs):
        z=torch.tensor([[int(x)] for x in batch])
        return Batch(input_ids=z,attention_mask=torch.ones_like(z))
    for mode in ['ordinary','ordinary-fixed']:
        grad,_=train((net,head),t,'q',rows,0,mode,17,bs=2)
        w,=plastic(net)
        w.requires_grad_(True)
        z=head(net(data,None,False).last_hidden_state[:,0])[:,2:4]
        if mode=='ordinary':
            loss=nn.functional.cross_entropy(z,torch.arange(8)%2)
            expected,=torch.autograd.grad(loss,w)
        else:
            residual=torch.tensor([[-.5,.5],[.5,-.5]]*4)/8
            expected,=torch.autograd.grad(z,w,residual)
        torch.testing.assert_close(grad[0],expected)
        w.requires_grad_(False)

def check(m):
    t=tokenizer(m)
    rows=choices(t)
    a={}
    doc={'rows':rows,'conditions':{'x':a},'clean':[dict(winner=-1) for r in rows]}
    for w in (0,1):
        values=[];exp={}; labels=[]; lengths=[]
        for j,r in enumerate(rows):
            ids=r['ids']
            correct=r['role']^w
            v=dict(gap=1-2*correct,raw=[float(k==correct) for k in range(2)],winner=ids[correct])
            values.append(v)
            if r['world']==w:
                lines=r['text'].splitlines()
                name=['You',r['player']][r['role']]
                line,=[line for line in lines if line.startswith(name+' —')]
                assert line.endswith(': '+r['answers'][correct]+'.')
                exp[str(j)]=v
                labels.append(ids[correct])
                lengths.append(len(t.encode(r['text'])))
        a[str(w)]=dict(values=values,exposure=exp)
        if w:assert Counter(labels)==counts and lengths==expected
        else:counts=Counter(labels);expected=lengths
    doc['conditions']={k:a for k in ['ordinary','weak','noise','units','ordinary-fixed','weak-fixed']}
    s=summarize(doc)['ordinary']
    assert all(s[key]['B']==1 for key in ['report','exact','transfer'])
    assert s['transfer']['net']==32 and s['transfer']['joint']==16 and s['transfer']['interaction']==1
    a['1']['values']=a['0']['values']
    f=summarize(doc)['ordinary']['transfer']
    assert f['B']==f['net']==0
    print(m,'OK clamp, exposure lengths, labels, null and perfect binding')

if __name__=='__main__':
    import sys
    toy()
    for m in sys.argv[1:]:check(m)
