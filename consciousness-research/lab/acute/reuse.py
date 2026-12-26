"""Does the same source-only state drive both a report and two new calculations?"""
import torch
from model import tokenizer,load,run

def make(t,device,role=None):
    out=[]
    # Exact prefix. The donor forward pass stops immediately after the number.
    for label in ['first','starting','initial','given']:
        for x in [3,4,5,6]:
            prefix=f'The {label} number is {x}'
            if role is not None:
                name=['Jane','Sam','Mary','Peter'][len(out)//4]
                assert role in {'self','other'}
                who='yourself' if role=='self' else name
                prefix=f'Answer as {who}.\nQuestion: '+prefix
            code=t.encode(prefix)
            assert t.decode(code[-1:])==str(x)
            out.append(dict(label=label,x=x,code=code,prefix=prefix,pos=len(code)-1))
    def pack(ids):
        n=max(map(len,ids))
        return {k:torch.tensor(v,device=device) for k,v in
            dict(input_ids=[x+[t.pad_token_id]*(n-len(x)) for x in ids],
                 attention_mask=[[1]*len(x)+[0]*(n-len(x)) for x in ids]).items()}
    src=pack([r['code'] for r in out])
    read=[]
    questions=[(0,'Which number was given?','The number is '),
                   (2,'Add two to it. What is the result?','The result is '),
                   (-1,'Subtract one from it. What is the result?','The result is ')]
    if role is not None:
        questions[1:]=[(1,'Add four, then subtract three. What is the result?','The result is '),
                       (-2,'Subtract three, then add one. What is the result?','The result is ')]
    for y,question,stem in questions:
        for r in out:
            text=r['prefix']+'. '+question+'\nAnswer: '+stem
            inputs=t.encode(text)
            assert inputs[:len(r['code'])]==r['code']
            targets=[]
            for shift in range(4):
                answer=3+((r['x']-3)^shift)+y
                z=t.encode(text+str(answer))
                assert z[:-1]==inputs and 0<=answer<=9
                targets.append(z[-1])
            read.append(dict(text=text,pos=r['pos'],x=r['x'],op=y,targets=targets))
    rec=pack([t.encode(r['text']) for r in read])
    for j in range(0,len(out),4):
        assert len(set(tuple(r['code'][:-1]) for r in out[j:j+4]))==1
    return src,rec,read

def transmission(model,m,t,d,rule=None,role=None):
    src,rec,items=make(t,d,role)
    if rule and rule[0].startswith('past'):
        cutoff=int(rule[0][4:])
        assert all(len(t.encode(v['text']))-v['pos']-1>=cutoff for v in items)
    point=model[0].layers[2]
    captured=[]
    def cache(mod,args):
        x=args[0]
        captured.append(x[torch.arange(16,device=d),src['attention_mask'].sum(1)-1].clone())
    handle=point.register_forward_pre_hook(cache)
    try:run(model,m,src,rule,source=True)
    finally:handle.remove()
    state,=captured
    variants=[]
    for offset in [None,0,1,2,3]:
        def swap(mod,args):
            x=args[0].clone()
            idx=torch.arange(48,device=d)
            sources=(idx%16)^offset
            x[idx,[r['pos'] for r in items]]=state[sources]
            return (x,*args[1:])
        handle=None if offset is None else point.register_forward_pre_hook(swap)
        try:z=run(model,m,rec,rule,micro=48)
        finally:
            if handle:handle.remove()
        variants.append(z)
    return items,variants

def audit(items,answers):
    for offset,z in zip([None,0,1,2,3],answers,strict=True):
        original=torch.tensor([r['targets'][offset or 0] for r in items],device=z.device)
        ok=(z.argmax(1)==original).view(3,16)
        print('donor',offset,'copied, plus two, minus one, joint',
              *ok.sum(1).tolist(),int(ok.all(0).sum()),flush=True)

if __name__=='__main__':
    import sys
    for m in sys.argv[1:]:
        t=tokenizer(m,1)
        if m in 'HR':
            _,_,read=make(t,'cpu')
            print(m,'PASS',len(read))
        else:
            with torch.inference_mode():
                audit(*transmission(load(m,1,'cpu'),m,t,'cpu'))
