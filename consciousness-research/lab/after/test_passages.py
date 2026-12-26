"""Verify disjoint training passages and common dose texts, no model inference."""
from stimuli import CONFIRM,passages
from learn import tokenizer
import sys

def check(m):
    t=tokenizer(m)
    dev,*_=passages(t,17,extra=True)
    used=set(dev)
    batches=[]
    for seed in CONFIRM:
        x,*_=passages(t,seed,bank='held',extra=True)
        assert len(set(x))==16 and not used.intersection(x[:8]) and x[8:]==dev[8:]
        used.update(x)
        batches.append(x[:8])
        print(m,seed,x[:8])
    return batches

if __name__=='__main__':
    result=[check(k) for k in sys.argv[1:]]
    assert result and all(b==result[0] for b in result)
