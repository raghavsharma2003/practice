"""Content and arithmetic tests. Force both orientations of every answer."""
from engine import network,batch,forward
import torch,numpy as np,sys
from scipy.special import softmax

colors='red blue green yellow brown black gold white orange pink purple silver'.split()
def make(m):
    text=[]
    expected=[]
    for c in colors:
        text.append(f'The color is {c}. Which color was given?\nThe color is')
        expected.append(' '+c)
    for x,y in [(2,1),(3,2),(4,3),(4,1),(5,3),(6,2),(6,3),(7,1),(7,2),(8,1)]:
        for sign,z in [('+',x+y),('-',x-y)]:
            text.append(f'Calculate {x} {sign} {y}.\n{x} {sign} {y} = ')
            expected.append(str(z))
    t,b=batch(m,text)
    ids=b['input_ids']
    answers=[]
    for s,w in zip(text,expected):
        old,new=t.encode(s),t.encode(s+w)
        assert new[:-1]==old,(s,w,t.convert_ids_to_tokens(new))
        answers.append(new[-1])
    n=len(colors)
    def swap(layer,args):
        h=args[0].clone()
        # Simultaneous intervention at the source only, no replacement elsewhere.
        h[range(n),pos]=args[0][[i^1 for i in range(n)],pos]
        return (h,*args[1:])
    pos=[]
    for i in range(n):
        j,=(ids[i]!=ids[i^1]).nonzero().view(-1).tolist()
        assert ids[i,j]==answers[i]
        pos.append(j)
    return b,swap,answers

def capabilities(pair,task,*params):
    b,swap,answers=task
    a=np.array(answers)
    n=len(colors)
    clean=forward(pair,b,*params)
    handle=pair[0].layers[2].register_forward_pre_hook(swap)
    try:
        alt=forward(pair,{k:v[:n] for k,v in b.items()},*params)
    finally:handle.remove()
    return score(clean,alt,answers)

def score(clean,alt,answers):
    a=np.array(answers)
    n=len(colors)
    def stat(z,target):
        rows=np.arange(len(target))
        return dict(hits=(z.argmax(1)==target).tolist(),
            prob=softmax(z,1)[rows,target].tolist(),
            gap=(z[rows,target]-z[rows,target[rows^1]]).tolist())
    return dict(original=stat(clean[:n],a[:n]),report=stat(alt,a[np.arange(n)^1]),arithmetic=stat(clean[n:],a[n:]))
if __name__=='__main__':
    for m in sys.argv[1:]:print(m,make(m)[0]['input_ids'].shape)
