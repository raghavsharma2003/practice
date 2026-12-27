"""Small chat weights with both real token mixers. Require exact endpoints for both directions."""
from model import load,tokenizer
from passage_core import Receiver
from transfer_stories import settings,lock
from items import prompt
import torch,sys

@torch.inference_mode()
def demo(m):
    t=tokenizer(m,1)
    model=load(m,1,'cpu')
    large='H' if m=='g' else 'R'
    rule=settings(large,lock(large),0)['arms'][0]
    texts=[prompt(m,'plain',who,'Where were you the day you first flew in a plane?',stem)
           for who,stem in [('yourself','I'),('John','I'),('yourself','Well, I')]]
    ids=list(map(t.encode,texts))
    repeats=[]
    for rev in [False,True]:
        machine=Receiver(model,t,rule,ids,max(map(len,ids)),4,rev)
        check=[]
        for base in (0,1):
            d,raw,z0,z1=machine.endpoint(base)
            assert (d!=0).any() and not torch.equal(z0,z1)
            z2,real=machine.replay(base,d*.5)
            check.extend([d,z0,z1,z2,real])
            print(m,rev,base,'exact',z0.argmax(1).tolist(),z1.argmax(1).tolist(),flush=True)
        repeats.append(check)
    for a,b in zip(*repeats,strict=True):assert torch.equal(a,b)

if __name__=='__main__':
    for m in sys.argv[1:]:demo(m)
