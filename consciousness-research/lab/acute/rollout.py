"""Do the changed winners suffice to change free answers, without carrying a changed hidden history?"""
import sys,time,json
from pathlib import Path
import torch
from model import inputs,run,load,release
from timing import hook
from held import arms
from measure import scale
from validate_phase import validation

def first_winners(model,m,b,spec,micro=16):
    c=run(model,m,b,micro=micro)
    yield 'clean',c.argmax(1)
    for name,kind,seed in arms(spec['seeds']):
        z=run(model,m,b,spec['rule'],kind,seed,micro=micro)
        if name=='pulse':yield 'raw',z.argmax(1)
        yield name,torch.cat([scale(x,y,spec['dose'])[0].argmax(1)
                              for x,y in zip(c.split(64),z.split(64),strict=True)])

def clock(ids,stop):
    # T = number of original non-pad positions, fixed even as emitted words are appended.
    return torch.arange(ids.size(1),device=ids.device)[None,:]<stop[:,None]

def greedy(model,m,b,pad,winner,length,mode='restore',rule=None,micro=32):
    """Each row carries one fixed first token and then its own greedy history."""
    n=len(winner)
    assert length>=2 and n==len(b['input_ids'])
    assert mode in ['restore','carry','maintain']
    if mode!='restore':assert rule[0]=='phase'
    width=b['input_ids'].size(1)
    dev=b['input_ids'].device
    ids=torch.full((n,width+length),pad,device=dev,dtype=torch.long)
    ids[:,:width]=b['input_ids']
    stop=b['attention_mask'].sum(1)
    idx=torch.arange(n,device=dev)
    ids[idx,stop]=winner
    for step in range(1,length):
        predictions=[]
        for j in range(0,n,micro):
            s=slice(j,j+micro)
            tokens=ids[s,:width+step]
            pack=dict(input_ids=tokens,attention_mask=clock(tokens,stop[s]+step).long())
            if mode=='carry':
                with hook(model[0],rule,active=clock(tokens,stop[s])):
                    z=run(model,m,pack,micro=micro)
            else:
                z=run(model,m,pack,rule if mode=='maintain' else None,micro=micro)
            predictions.append(z.argmax(1))
        ids[idx,stop+step]=torch.cat(predictions)
    return ids.gather(1,stop[:,None]+torch.arange(length,device=dev)).tolist()

def strings(t,ids):
    # Retain the entire ID stream for scoring and stop only the display at special tokens.
    excluded=set(t.all_special_ids)
    def one(seq):
        n=next((i for i,x in enumerate(seq) if x in excluded),len(seq))
        return t.decode(seq[:n],clean_up_tokenization_spaces=False).split('\n')[0]
    return [one(row) for row in ids]

@torch.inference_mode()
def collect(m,spec,folder,device='cuda',limit=None):
    torch.set_num_threads(4 if device=='cuda' else 1)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    rows=validation(m)[:limit]
    t,b,eq=inputs(m,rows,device)
    assert all(eq)
    def ready(label):print(label,round(time.monotonic()-start,1),flush=True)
    def response(ids):return dict(ids=ids,text=strings(t,ids))
    def generate(model,first,mode='restore'):
        return response(greedy(model,m,b,t.pad_token_id,first,spec['length'],mode,spec['rule']))
    base=load(m,0,device)
    y=generate(base,run(base,m,b).argmax(1))
    ready('base')
    del base
    release()
    model=load(m,1,device)
    first={name:value.tolist() for name,value in first_winners(model,m,b,spec)}
    ready('recomputed all first tokens')
    assert list(first)[:3]==['clean','raw','pulse']
    # Cache the deterministic clean completion for each distinct (prefix, first token).
    # All clean replays share this exact table. Keep the prompt shape and order of
    # the pulse for its restore, carry and maintain comparisons.
    keys={}
    table={}
    for name in ['pulse']+[k for k in first if k!='pulse']:
        keys[name]=[table.setdefault((j,w),len(table)) for j,w in enumerate(first[name])]
    ix,w=map(list,zip(*table))
    assert ix[:len(rows)]==list(range(len(rows)))
    assert len(rows)%32==0
    replay=greedy(model,m,{k:x[ix] for k,x in b.items()},t.pad_token_id,
                   torch.tensor(w,device=device),spec['length'])
    ready('replayed '+str(len(replay)))
    with (folder/(m+'.rollout.txt')).open('x') as f:
        def emit(x):print(json.dumps(x,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows,first=first,keys=keys))
        emit(dict(base=y))
        emit(dict(restore=response(replay)))
        for mode in ['carry','maintain']:
            values=generate(model,torch.tensor(first['pulse'],device=device),mode)
            emit({mode:values})
            ready(mode)
        emit({'complete':True})

if __name__=='__main__':
    m=sys.argv[1]
    if m in ['g','q']:
        collect(m,dict(rule=['phase','all','branch',.1],seeds=[1543],dose=.08,length=4),
                Path(sys.argv[2]),'cpu',32)
    else:
        collect(m,json.loads(Path('ROLLOUT.json').read_text())[m],Path(sys.argv[2]))
