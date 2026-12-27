"""Synthetic transport audit for UNSAID. Use only named code, no project imports or fixtures."""
import ast
from pathlib import Path
from collections import defaultdict,namedtuple
Max=namedtuple("Max",["values","indices"])
from itertools import product
from types import SimpleNamespace
import re, time
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
def load(src, names):
    tree=ast.parse((ROOT/src).read_text())
    tree.body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    for n in tree.body:n.decorator_list=[]
    exec(compile(tree,src,'exec'),globals())

class Matrix(np.ndarray):
    @property
    def device(self): return 'cpu'
    def clone(self):return self.copy()
    def amax(self,axis):return M(np.asarray(self).max(axis))
    def double(self): return self.astype('float64')
    def max(self,axis,keepdim):
        return Max(M(np.max(np.asarray(self),axis,keepdims=keepdim)),
                M(np.argmax(np.asarray(self),axis,keepdims=keepdim)))
    def argmax(self,axis):return M(np.argmax(np.asarray(self),axis))
    def gather(self,axis,indices):return M(np.take_along_axis(self,indices,axis))
    def logsumexp(self,axis,keepdim):return M(np.logaddexp.reduce(self,axis=axis,keepdims=keepdim))
    def softmax(self,axis):return M(np.exp(self-self.logsumexp(axis,True)))
    def abs(self):return M(np.abs(self))
    def square(self):return M(np.square(self))
    def sqrt(self):return M(np.sqrt(self))
    def sum(self,axis,keepdim=False):return M(np.asarray(self).sum(axis,keepdims=keepdim))
    def cpu(self):return self
    def numpy(self):return np.asarray(self)
def M(x):return np.asarray(x).view(Matrix)
torch=SimpleNamespace(arange=lambda n,device=None:np.arange(n),equal=np.array_equal,tensor=lambda x,device=None:M(x),cat=lambda xs,d:M(np.concatenate(xs,d)),
                      stack=lambda xs,d:M(np.stack(xs,d)))
load('unsaid_inputs.py',{'events','menu','panels'})
load('unsaid_core.py',{'respond','distances'})
load('unsaid.py',{'batches','study'})
def bits(cache):return cache.copy()
class Tokenizer:
    def __init__(self):self.v=[' was',' never',' A',' B']
    def encode(self,s):
        v=[]
        for tok in re.findall(r' [a-zA-Z]+|.',s,re.S):
            if tok not in self.v:self.v.append(tok)
            v.append(self.v.index(tok))
        return v
    def decode(self,v):return ''.join(self.v[i] for i in v)
t=Tokenizer()
rows=[dict(text=f'Question: {i}?\nAnswer: I') for i in range(139)]
for r in rows:r['n']=len(t.encode(r['text']))
cases=[dict(row=i,group='sign',seeds=[2*i,2*i+1],target=[int(i%2==0),i%2]) for i in range(len(rows))]
def roster(*a):return cases
def prepare(*a):return t,rows,None,dict(arms=[{}])
def network(*a):pass
class Interrupted:
    def __init__(self,model,inputs,t,width,arm,seeds):
        self.s=np.array(seeds)
        for ids,s in zip(inputs,seeds):
            assert t.decode(ids)==rows[s//2]['text']
            assert width==max(r['n'] for r in rows[(s//128)*64:(s//128+1)*64])
    def prefill(self,cut):
        self.cut=cut
        self.z=M(np.eye(4)[(self.s%2) ^ ((self.s//2+1)%2)]*2.)
        self.v=self.s[:,None]
        self.cache=self.v.copy()
    def verify(self):pass
    def append(self,ids):
        assert ids[::2]==ids[1::2]
        v=np.array([0.,.01,.02,.03])
        return M(v[None,:]*(1+self.s[:,None])+self.cut)
saved={}
def save(path,**kwargs):saved[str(path)]=kwargs
save_numpy=np.savez_compressed
np.savez_compressed=save
print_orig=print
def print(*a,**k):pass
for reverse in [False,True]: study('H','sign',Path(str(reverse)),reverse)
np.savez_compressed=save_numpy
a,b=saved.values()
assert a['queries']==list(range(26))
assert all(np.array_equal(a[k],b[k]) for k in a)
assert a['idx']==list(range(len(cases)))
for i,case in enumerate(cases):
    assert a['values'][i,:,0].tolist()==case['seeds']
    assert a['prefix'][i,[2,6]].tolist()==case['target']
    q=panels(t,rows[i]['text'],[0,1])
    for j,(ids,o0,o1,mark) in enumerate(q):
        text=t.decode(ids)
        if j<24:
            mapping={word:' '+letter for letter,word in re.findall('([AB]) =( [a-z]+)\\n',text)}
            assert len(mapping)==2
            if j<8:assert 'Recorded next word' not in text and mark==-1
            else:assert f'Recorded next word:{t.decode([mark])}\n' in text and mark==j//8-1
            order=[' was',' never']
            if 'other word' in text:order.reverse()
            assert [t.decode([o0]),t.decode([o1])]==[mapping[k] for k in order]
        else:assert (o0,o1)==(0,1)
        for slot,s in enumerate(case['seeds']):
            for cut in range(2):
                row=a['answers'][i,cut,j,2+5*slot:7+5*slot]
                expected=np.array([0.,.01,.02,.03])*(1+s)+cut
                assert row[0]==3 and np.array_equal(row[1:4],expected[[3,o0,o1]])
print_orig('PASS: 139 synthetic cases, partial and full batches, opposite candidate assignments, 26 suffix mappings, both arms, both slots, query 0 sham, reversed payload, bitwise identical sorted results.')

# Synthetic numerical edge in a naive downstream implementation of the written bound.
# It is not a claim about an actual scorer.
t,h = distances(M([[0.,0.],[0.,2.**-25]]))[0]
single=.5*(1+t)
naive=.5*(1+min(1-(1-t)**3,np.sqrt(1-(1-h)**6)))
stable=.5*(1+min(-np.expm1(3*np.log1p(-t)),np.sqrt(-np.expm1(6*np.log1p(-h)))))
assert naive<single<stable
print_orig(f'TV={t}, H²={h}, one-call={single}, naive U3={naive}, stable U3={stable}')
