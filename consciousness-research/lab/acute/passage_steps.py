"""Use whole messages up to a varying block, then none. Try both parts of the next one."""
from pathlib import Path
import sys,time,json,torch
from passage import Receiver,spec,build,words,digest,groups,SEEDS,load,tokenizer,project

def trace(machine,base,d,split,words,smoke=False):
    keys=list(split)
    whole=[machine.paths[base][2]]
    include=(0,machine.depth//2,machine.depth-1) if smoke else range(machine.depth)
    def take(z):return z.gather(1,words).cpu().tolist()
    def run(k,edit):
        exact=[]
        def step(i,h):
            if i>k:return h
            if i==k and edit is not None:
                return (h.double()+edit.double()).to(h.dtype)
            t=(h.double()+d[i]).to(h.dtype)
            exact.append((machine.paths[1-base][1][i]==t).all())
            return t
        z=machine.checked(base,step)
        assert not exact or torch.stack(exact).all()
        return z
    levels=[take(whole[0])]
    parts={key:[] for key in keys}
    for k in include:
        full=run(k,None)
        for key in keys:
            p=split[key][k]
            parts[key].append([take(run(k,p)),take(run(k,d[k]-p))])
        levels.append(take(full))
    assert torch.equal(full,machine.paths[1-base][2])
    answer=[]
    for j in range(len(words)):
        row={key:[[x[j] for x in item] for item in data] for key,data in parts.items()}
        answer.append(dict(levels=[x[j] for x in levels],parts=row))
    return answer

@torch.inference_mode()
def collect(m,seed,folder,rev):
    started=time.monotonic()
    assert seed in SEEDS
    small=m in 'gq'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    obj=spec(m)
    t=tokenizer(m,1)
    if not small:assert obj['words']==words(t)
    model=load(m,1,'cpu' if small else 'cuda')
    bases,_,_=build(model,t,obj,seed,rev)
    active=['pc16' if small else 'pc64','ai']
    meta=dict(model=m,seed=seed,sha=digest(json.dumps(obj,separators=(',',':')).encode()),
              basis={k:digest(bases[k].contiguous().numpy().tobytes()) for k in active})
    entries={}
    for w,b,rows in groups(obj,rev):
        machine=Receiver(model,t,obj['rule'],[r['ids'] for r in rows],w,b,rev)
        tokens=torch.tensor([[x['clean'],x['pulse']] for x in rows[::2]],
                            device=machine.device).repeat_interleave(2,0)
        for base in (0,1):
            d,raw,z0,z1=machine.endpoint(base)
            split={k:project(d,bases[k].to(machine.device)) for k in active}
            data=trace(machine,base,d,split,tokens,small)
            for r,item in zip(rows,data,strict=True):
                key=r['index'],r['name'],base
                assert key not in entries
                entries[key]=dict(key=key,**item)
            print(w,len(rows),base,len(entries),round(time.monotonic()-started,2),flush=True)
        del machine
    meta['records']=[entries[k] for k in sorted(entries)]
    with (folder/f'{m}.{seed}.steps.txt').open('x') as f:
        print(json.dumps(meta,separators=(',',':'),allow_nan=False),file=f)

if __name__=='__main__':
    m,s,folder=sys.argv[1:4]
    collect(m,int(s),Path(folder),len(sys.argv)>4)
