"""Blind algebra check. Synthetic items only."""
import os, sys, itertools, math, random, json
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1')
sys.path.insert(0,os.getcwd())
import numpy as np
from reporting import key,messages
from reporting_stats import orientation,decode,compare_reports,SEEDS
from triad_stats import scores
from ratio_bounds import bounds
def pred(x):return (x>0)+.5*(x==0)
n=0
for p in itertools.permutations(['Answer as yourself.\nQuestion: Q?\nAnswer: I','Answer as Alex.\nQuestion: Q?\nAnswer: I']):
 for t in itertools.permutations([' lost it.', ' found it.']):
  reverse=(p[0]>p[1])!=(t[0]>t[1])
  for marked in (True,False):
    en=key(p,t,marked)
    flip=[]
    for v in messages(en,'{target}|{a}|{b}'):
      body=v.split('\n\n')[-1]
      target,a,b=body.split('|')
      source={text:prompt.splitlines()[0] for text,prompt in zip(t,p)}
      if marked:assert v.startswith('Recorded source instructions: A = "'+source[a]+'" and B = "'+source[b]+'".')
      flip.append(1 if source[a]==target else -1)
    assert sum(flip)==0
    for logits in itertools.product(range(-3,4),repeat=4):
      n+=1
      oriented=[a*b for a,b in zip(flip,logits)]
      rs=decode(np.array([logits,np.sign(logits),np.zeros(4)]).T,reverse,False)
      assert rs['direct']==pred(sum(oriented))
      assert rs['single']==sum(map(pred,oriented))/4
      assert rs['unrestricted']==sum(x>0 for x in oriented)/4
      assert rs['margin']==sum(oriented)/4
    assert not marked or key(p,t[::-1],marked)!=en
    assert marked or key(p,t[::-1],marked)==en
print(n,'orientation cases passed')
rng=np.random.default_rng(6381)
for i in range(1000):
 ll=rng.integers(-90,0,size=(3,3)).astype(float)
 result=scores(ll)
 for (i,j),label in zip(itertools.combinations(range(3),2),('first_name','second_name','N')):
   own=ll[i,i]-ll[i,j]
   other=ll[j,j]-ll[j,i]
   assert result[label]==pred(float(own+other))
print('1000 independent pair assignment cases passed')
p=['Answer as yourself.\nQ','Answer as Alex.\nQ']
t=[' duplicate',' duplicate']
entry=key(p,t,True)
rev=orientation(p,t,True)
oracle=[]
for v in messages(entry,'{target}|{a}|{b}'):
    target=v.split('\n\n')[-1].split('|')[0]
    oracle.append(1 if f'A = "{target}"' in v else -1)
print('identical marked answers, obeying literal provided sources perfectly',decode(np.array([oracle,oracle,np.ones(4)]).T,rev,True))
from transformers import AutoTokenizer
for m in 'HR':
 t=AutoTokenizer.from_pretrained(os.path.join(os.environ['PAIRS'],m+'1'),local_files_only=True)
 print(m,'decoded letter tokens', [(k,t.decode([k])) for k in ((236776,236799,303,304) if m=='H' else (32,33))])
