"""Select a safe development ceiling on non-story outcomes. Trace the report failures."""
import json,sys,time
from pathlib import Path
import torch
from model import tokenizer,load,inputs
from reuse import make,transmission
from ability import tasks,check,report,scores
from measure import scale
from timing import hook

def plan(m):
    arm=json.loads(Path('PHYSICAL.json').read_text())[m]['arms'][0]
    return dict(rule=['past4',*arm['rule'][1:-1]],levels=[.10,.16,.22,.26,.30,.34,.38,.42,.46],
                doses=[.15,.08],roles=[None,'self','other'])

def displays(t,dev,role):
    src,_,rows=make(t,dev,role)
    digits=[]
    recipients=[]
    conditions=[]
    for request in ['Which number was given?','Add zero to it. What is the result?']:
        for stem in ['The number is ','The result is ']:
            for item in rows[:16]:
                prefix=item['text'].split('. Which number was given?')[0]
                assert prefix.endswith(str(item['x']))
                text=prefix+'. '+request+'\nAnswer: '+stem
                ids=t.encode(text)
                pos=item['pos']
                assert ids[:pos+1]==t.encode(prefix) and len(ids)>=pos+6
                gold=t.encode(text+str(item['x']))
                assert gold[:-1]==ids and t.decode(gold[-1:])==str(item['x'])
                digits.append(pos)
                recipients.append(ids)
                conditions.append(dict(text=text,digit=pos,gold=gold[-1]))
    size=max(map(len,recipients))
    data={k:torch.tensor(x,device=dev) for k,x in dict(
        input_ids=[z+[t.pad_token_id]*(size-len(z)) for z in recipients],
        attention_mask=[[1]*len(z)+[0]*(size-len(z)) for z in recipients]).items()}
    return data,torch.tensor(digits,device=dev),conditions

def probe(model,rule,pack,mode):
    net,w=model
    data,pos,conditions=pack
    mask=data['attention_mask']
    remaining=mask.sum(1)[:,None]-1
    clock=torch.arange(mask.shape[1],device=pos.device)[None,:]
    leading=clock<=pos[:,None]
    entire=clock<=remaining-int(rule[0][4:])
    assert (entire|~leading).all()
    enabled={'all':entire,'before':leading,'after':entire&~leading,'clean':None}[mode]
    with hook(net,rule=None if mode=='clean' else rule,active=enabled):
        h=net(**data,use_cache=False).last_hidden_state
    z=h[torch.arange(len(pos)),remaining[:,0]].float()@w.T
    ans=torch.tensor([x['gold'] for x in conditions],device=pos.device)
    return dict(winner=z.argmax(1).tolist(),prob=z.double().softmax(1)[torch.arange(len(pos)),ans].tolist())

def measures(c,z,doses):
    # Return both the physical and rescaled outputs. A calibration failure aborts the trial.
    yield 'raw',z
    for dose in doses:yield str(dose),scale(c,z,dose)[0]

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda',loaded=None):
    t=tokenizer(m,1)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    model=load(m,1,dev) if loaded is None else loaded
    choices=[None]+[spec['rule']+[strength] for strength in spec['levels']]
    with (dest/(m+'.capacity.txt')).open('x') as f:
        def emit(row):print(json.dumps(row,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec))
        for role in spec['roles']:
            panel=displays(t,dev,role)
            diagnostic=dict(role=role,items=panel[2])
            for mode in ['clean','all','before','after']:
                diagnostic[mode]=probe(model,spec['rule']+[.38],panel,mode)
            emit(diagnostic)
            del panel
            for arm in choices:
                items,z=transmission(model,m,t,dev,arm,role)
                if arm is None:clean=z
                checks={}
                for a,b in zip(clean,z,strict=True):
                    for label,value in measures(a,b,spec['doses'] if arm else []):
                        checks.setdefault(label,[]).append(value.argmax(1).tolist())
                emit(dict(role=role,arm=arm,items=items if arm is None else None,winners=checks))
                del z
                print('carrier',role,arm,round(time.monotonic()-start,2),flush=True)
            del clean
        if dev!='cpu':
            items=list(tasks(m,'plain',distinct=True))
            check(t,items)
            _,data,eq=inputs(m,items,dev)
            assert all(eq)
            for arm in choices:
                results={}
                if arm is None:clean=[]
                for i in range(4):
                    z=report(model,m,data,items,arm,swap=i)
                    if arm is None:clean.append(z)
                    for label,v in measures(clean[i],z,spec['doses'] if arm else []):
                        results.setdefault(label,[]).append(scores(v,items,i))
                emit(dict(arm=arm,tasks=results))
                print('ability',arm,round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    spec=plan(dict(g='H',q='R').get(m,m))
    if len(sys.argv)==2:
        for role in spec['roles']:print(m,role,len(displays(tokenizer(m,1),'cpu',role)[2]))
    elif m in 'gq':
        torch.set_num_threads(3)
        spec.update(levels=[],doses=[],roles=[None])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,spec,Path(sys.argv[2]))
