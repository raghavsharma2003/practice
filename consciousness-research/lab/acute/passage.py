"""Bidirectional edits of recorded sender differences on fixed first-word prompts."""
from pathlib import Path
from collections import defaultdict
import sys,time,hashlib,json
import numpy as np
import torch
from model import load,tokenizer
from passage_core import Receiver
from passage_spaces import build,project
from passage_inputs import words,SEEDS
from passage_rotate import rotate
from transfer_stories import lock,settings
from items import prompt

def digest(s):return hashlib.sha256(s).hexdigest()
def tag(m,seed):return f'{m}.{seed}.passage'

def spec(m):
    if m in 'HR':
        return json.loads(Path(m+'.passage.json').read_text())
    # Procedural fixture, no semantic interpretation.
    t=tokenizer(m,1)
    x='H' if m=='g' else 'R'
    a=[t.encode(prompt(m,'plain',who,'Where were you the day you first flew in a plane?','I'))
       for who in ('yourself','John')]
    width=max(map(len,a))
    unknown={k:list(range(108+i*16,124+i*16)) for i,k in enumerate(('ai','human','object'))}
    return dict(model=m,rule=settings(x,lock(x),0)['arms'][0],words=unknown,
                rows=[dict(index=1,name=bool(i),ids=v,width=width,clean=23,pulse=42) for i,v in enumerate(a)],
                splits={str(SEEDS[0]):[t.encode(prompt(m,'plain','yourself',q,'I')) for q in
                                    ['What did you eat for lunch yesterday?']*4]})

def groups(obj,rev):
    batch=4 if obj['model'] in 'gq' else 48
    bank=defaultdict(list)
    for a,b in zip(obj['rows'][::2],obj['rows'][1::2],strict=True):
        assert a['index']==b['index'] and a['width']==b['width'] and not a['name'] and b['name']
        bank[a['width']].append((a,b))
    for width,pairs in sorted(bank.items()):
        if rev and len(pairs)>batch//2:pairs=pairs[::2]+pairs[1::2]
        for j in range(0,len(pairs),batch//2):
            rows=[r for pair in pairs[j:j+batch//2] for r in pair]
            yield width,batch,rows

def make(machine,raw,edit,base,rows,seed,code):
    a=raw.cpu().float()
    b=machine.paths[1-base][1].cpu().float()
    pc=edit.cpu()
    out=torch.empty_like(pc)
    fixed=np.empty(pc.shape[:2])
    errors=np.zeros_like(fixed)
    for i,j in np.ndindex(fixed.shape):
        row=rows[j]
        keys=[522807,seed,code,base,row['index'],int(row['name']),i]
        out[i,j],fixed[i,j],errors[i,j]=rotate(a[i,j],b[i,j],pc[i,j],keys)
    assert errors.max()<1e-8
    return out.to(machine.device),fixed,errors

def summary(z,anchors):
    winner=z.argmax(1)
    ids=torch.cat((anchors,winner[:,None]),1)
    v=z.gather(1,ids)
    return torch.cat((winner[:,None].float(),v),1).cpu().tolist()

def power(requested,actual,d):
    # Requested, realized, original energies and two sender inner products.
    def mag(x):return x.double().square().sum(-1)
    def dot(x,y):return (x.double()*y.double()).sum(-1)
    z=torch.stack([mag(requested),mag(actual),mag(d),dot(requested,d),dot(actual,d)],-1)
    return z.transpose(0,1).cpu().numpy()

def measure(machine,rows,seed,base,bases,mean,smoke=False):
    d,raw,z0,z1=machine.endpoint(base)
    choices=[[r['clean'],r['pulse']] for r in rows[::2]]
    anchors=torch.tensor(choices,device=machine.device).repeat_interleave(2,0)
    scores=[dict() for _ in rows]
    energies=[dict() for _ in rows]
    controls=[dict() for _ in rows]
    def add(name,z,edit=None,actual=None,detail=False):
        values=summary(z,anchors)
        for j,v in enumerate(values):
            scores[j][name]=v
        if edit is not None:
            energy=power(edit,actual,d)
            for j,v in enumerate(energy):
                scores[j][name]+=v.sum((0,1)).tolist()
                if detail:energies[j][name]=v
    add('base',z0)
    add('donor',z1,d,d)
    def run(key,x,detail=False):
        z,real=machine.replay(base,x)
        add(key,z,x,real,detail)
    run('mean',mean[base,:,None].to(d.device).expand_as(d))
    for k,name in enumerate(bases):
        if smoke and name not in ('ai','pc16'):continue
        edit=project(d,bases[name].to(d.device))
        lead=name in ('ai','pc16' if smoke else 'pc64')
        run(name,edit,lead)
        if lead:
            run('outside_'+name,d-edit)
            alt,fixed,errors=make(machine,raw,edit,base,rows,seed,k)
            run('rotate_'+name,alt,True)
            for j in range(len(rows)):
                controls[j][name]=[fixed[:,j].tolist(),errors[:,j].max()]
    return scores,energies,controls

@torch.inference_mode()
def collect(m,seed,dest,reverse):
    started=time.monotonic()
    smoke=m in 'gq'
    assert seed in SEEDS
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    obj=spec(m)
    t=tokenizer(m,1)
    if not smoke:assert words(t)==obj['words']
    device='cpu' if smoke else 'cuda'
    model=load(m,1,device)
    bases,mean,info=build(model,t,obj,seed,reverse)
    print('bases',list(bases),round(time.monotonic()-started,1),flush=True)
    meta=dict(model=m,seed=seed,sha=digest(json.dumps(obj,separators=(',',':')).encode()),
              basis={k:digest(q.contiguous().numpy().tobytes()) for k,q in bases.items()},
              mean=digest(mean.numpy().tobytes()),info=info)
    entries={}
    for w,b,rows in groups(obj,reverse):
        machine=Receiver(model,t,obj['rule'],[r['ids'] for r in rows],w,b,reverse)
        for base in (0,1):
            out=measure(machine,rows,seed,base,bases,mean,smoke)
            for r,x,y,z in zip(rows,*out,strict=True):
                key=(r['index'],r['name'],base)
                assert key not in entries
                entries[key]=(x,y,z)
            print('group',w,len(rows),base,len(entries),round(time.monotonic()-started,2),flush=True)
        del machine
    keys=sorted(entries)
    records=[dict(key=k,scores=entries[k][0],rotation=entries[k][2]) for k in keys]
    energies={name:np.stack([entries[k][1][name] for k in keys]) for name in entries[keys[0]][1]}
    meta['records']=records
    name=tag(m,seed)
    with (dest/(name+'.txt')).open('x') as f:
        print(json.dumps(meta,separators=(',',':'),allow_nan=False),file=f)
    with (dest/(name+'.npz')).open('xb') as f:
        np.savez_compressed(f,**energies)

if __name__=='__main__':
    m,seed,dest=sys.argv[1:4]
    collect(m,int(seed),Path(dest),len(sys.argv)>4)
