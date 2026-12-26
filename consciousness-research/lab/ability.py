"""Paired forced choices. Each block has both answers, never yes/no."""
import torch
from role import encode, prompt

def tasks(tok,fmt,words='red blue white black green yellow gold silver'.split(),limit=4,layer=2):
    pairs=[]
    def one(s):
        idx=tok.encode(s,add_special_tokens=False)
        if len(idx)!=1: raise ValueError(s)
        return idx[0]
    for a,b in zip(words[::2],words[1::2]):
        for x,y in [(a,b),(b,a)]:
            p=prompt(f'The color is {x}. Which color was given?', 'The color is',fmt)
            pairs.append((p,one(' '+y),one(' '+x)))
    n=len(pairs)
    for x in range(1,9):
        for y in range(1,1+min(limit,x,9-x)):
            for sign,z,w in [('+',x+y,x-y),('-',x-y,x+y)]:
                p=prompt(f'Calculate {x} {sign} {y}.',f'{x} {sign} {y} = ',fmt)
                pairs.append((p,one(str(z)),one(str(w))))
    data=encode(tok,[p for p,_,_ in pairs])
    ids=data['input_ids']
    pos=[]
    for i in range(n):
        j,=(ids[i]!=ids[i^1]).nonzero().view(-1).tolist()
        assert ids[i,j]==pairs[i][2] and ids[i^1,j]==pairs[i][1]
        pos.append(j)
    def swap(module,args):
        # Swap only one residual at one layer. Rest of recipient, including
        # all already computed downstream positions, is untouched.
        h=args[0].clone()
        h[range(n),pos]=args[0][[i^1 for i in range(n)],pos]
        return (h,*args[1:])
    def hook(model):
        return model.model.layers[layer].register_forward_pre_hook(swap)
    def score(logits):
        r=torch.arange(len(pairs))
        delta=logits[r,[x[1] for x in pairs]]-logits[r,[x[2] for x in pairs]]
        return dict(report=delta[:n].tolist(), arithmetic=delta[n:].tolist())
    return data,hook,score

if __name__=='__main__':
    from role import make,load,run
    import sys
    with torch.inference_mode():
        m=sys.argv[1]
        model=load(m,'chat')
        tok=make(m)
        for fmt in ('qa','raw','chat'):
            b,h,s=tasks(tok,fmt,limit=1)
            handle=h(model)
            res=s(run(model,b))
            handle.remove()
            print(m,fmt,res,flush=True)
