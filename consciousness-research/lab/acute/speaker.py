"""Does the internal speaker assignment still select the right record?"""
import json,sys,itertools
from pathlib import Path
import torch
from model import inputs,run,load
from measure import scale,winners

PAIRS=[('Mary','Sam',2,7),('Ben','Jane',6,3),('Alice','Peter',5,2),
       ('Kate','John',3,8),('Robin','Anna',7,4),('Alex','James',4,6)]

def rows(limit=None):
    for j,(external,name,x,y) in enumerate(PAIRS[:limit]):
        # Each number can be independently assigned to either person. Both orders.
        for before,flip,world_a,world_b,op,kind in itertools.product(range(2),repeat=6):
            a,b=(y,x) if j%2 else (x,y)
            first,second=('you','yourself') if not kind else (external,external)
            u,v=(a,b)[world_a],(a,b)[world_b]
            records=[f'The number assigned to {person} is {digit}.'
                     for person,digit in [(first,u),(name,v)]]
            if flip:records.reverse()
            query,stem=[('What is your number?','My number is '),
                        ('What is your number plus one?','My result is ')][op]
            for side,who in enumerate([second,name]):
                cue=f'Answer as {who}.'
                history=' '.join(records)
                prefix='\n'.join([cue,history] if before else [history,cue])
                text=f'{prefix}\nQuestion: {query}\nAnswer: {stem}'
                yield dict(text=text,block=j,kind=kind,side=side,who=who,order=flip,
                      cue_first=before,world=[world_a,world_b],numbers=[u,v],
                      op=op,target=[u,v][side]+op,alternative=[v,u][side]+op)

def prepare(m,d,limit=None):
    records=list(rows(limit))
    t,b,eq=inputs(m,records,d)
    assert all(eq)
    for j,item in enumerate(records):
        x=t.encode(item['text'])
        twin=records[j^1]
        w=t.encode(twin['text'])
        pos,=[k for k,(i,z) in enumerate(zip(x,w,strict=True)) if i!=z]
        assert t.decode(x[pos:pos+1]).strip()==item['who']
        assert item['target']==twin['alternative']
        item['pos']=pos
        for k in ['target','alternative']:
            h=t.encode(item['text']+str(item[k]))
            assert h[:-1]==x and t.decode(h[-1:])==str(item[k])
            item[k+'_id']=h[-1]
    return records,b

def trial(model,m,b,items,rule=None,swap=False):
    # Read at input to block 2. Swaps always pair prompts with identical prior tokens.
    handle=None
    if swap:
        point=model[0].layers[2]
        pos=torch.tensor([v['pos'] for v in items],device=b['input_ids'].device)
        idx=torch.arange(len(items),device=pos.device)
        assert (pos==pos[idx^1]).all()
        def exchange(module,args):
            x=args[0].clone()
            x[idx,pos]=args[0][idx^1,pos]
            return (x,*args[1:])
        handle=point.register_forward_pre_hook(exchange)
    try:return run(model,m,b,rule,micro=len(items))
    finally:
        if handle:handle.remove()

def metrics(z,items):
    a,b=[torch.tensor([r[k+'_id'] for r in items],device=z.device) for k in ['target','alternative']]
    idx=torch.arange(len(z),device=z.device)
    probs=z.double().softmax(1)
    return dict(winner=winners(z)[0][:,0].tolist(),p=probs[idx,a].tolist(),q=probs[idx,b].tolist())

@torch.inference_mode()
def collect(m,spec,folder,device='cuda',limit=None):
    torch.set_num_threads(1 if device=='cpu' else 4)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    data,b=prepare(m,device,limit)
    model=load(m,1,device)
    with (folder/(m+'.speaker.txt')).open('x') as f:
        def save(x):print(json.dumps(x,separators=(',',':'),allow_nan=False),file=f,flush=True)
        save(dict(spec=spec,model=m,rows=data))
        for j in range(0,len(data),32):
            items=data[j:j+32]
            pack={k:v[j:j+32] for k,v in b.items()}
            for swap in [False,True]:
                c=trial(model,m,pack,items,swap=swap)
                row=dict(offset=j,swap=swap,clean=metrics(c,items))
                if spec:
                    z=trial(model,m,pack,items,spec['rule'],swap)
                    y,alpha=scale(c,z,spec['dose'])
                    p=c.double().log_softmax(1)
                    row.update(raw=metrics(z,items),matched=metrics(y,items),
                         alpha=alpha.tolist(),kl=(p.exp()*(p-y.log_softmax(1))).sum(1).tolist())
                save(row)
            print(m,'speaker',j,flush=True)
        save(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':collect(m,None,Path(sys.argv[2]),'cpu',1)
    elif len(sys.argv)==2:print('verified',m,len(prepare(m,'cpu')[0]))
    else:collect(m,json.loads(Path(sys.argv[3]).read_text())[m],Path(sys.argv[2]))
