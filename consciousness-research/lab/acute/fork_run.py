"""Share an altered prompt across a greedy trajectory and several incompatible requests."""
from pathlib import Path
import json,sys,time
from contextlib import contextmanager
import torch
from branches import build,pack
from model import tokenizer,load,run
from measure import scale
from timing import hook
from rollout import strings

@contextmanager
def cue(net,pos,swap):
    handle=None
    if swap:
        def transplant(module,args):
            x=args[0].clone()
            i=torch.arange(len(x),device=x.device)
            x[i,pos]=args[0][i^1,pos]
            return (x,*args[1:])
        handle=net.layers[2].register_forward_pre_hook(transplant)
    try:yield
    finally:
        if handle:handle.remove()

def apply(model,m,data,rows,arm,swap=False,collect=True):
    net,_=model
    n=len(rows)
    ids=data['input_ids']
    clock=torch.arange(ids.shape[1],device=ids.device)
    length=torch.tensor([r['n'] for r in rows],device=ids.device)
    pos=torch.tensor([r['role_pos'] for r in rows],device=ids.device)
    trace=[]
    out=[]
    for j in range(0,n,32):
        part=slice(j,j+32)
        batch={k:x[part] for k,x in data.items()}
        active=None if arm is None else clock[None,:]<(length[part,None]-arm['withdraw'])
        if active is not None:
            window=arm.get('window','both')
            assert window in ('first','rest','both')
            if window=='first':active=active & (clock[None,:]<6)
            if window=='rest':active=active & (clock[None,:]>=6)
            assert ((~active)|(batch['attention_mask']>0)).all()
        def read(module,args,result):
            h=result.last_hidden_state
            trace.append(h[torch.arange(len(h),device=h.device),length[part]-1].clone())
        handle=net.register_forward_hook(read) if collect else None
        try:
            params={} if arm is None else dict(rule=arm['rule'],control=arm['control'],seed=arm['seed'])
            with cue(net,pos[part],swap),hook(net,active=active,**(params or dict(rule=None))):
                out.append(run(model,m,batch,micro=32))
        finally:
            if handle:handle.remove()
    return torch.cat(out),torch.cat(trace) if collect else None

def probes(model,m,rows,packets,arm):
    free,reference=apply(model,m,packets['free'],rows,arm)
    data=[]
    for name,pack in packets.items():
        if name=='free':continue
        for swap in [False,True]:
            z,state=apply(model,m,pack,rows,arm,swap)
            # A donor swap intentionally changes the entire conditioning history.
            shift=(state.float()-reference.float()).abs().amax(1)
            i=torch.arange(len(z),device=z.device)
            keys=torch.tensor([r['probes'][name]['target'] for r in rows],device=z.device)
            p=z.float().softmax(1)
            data.append(dict(probe=name,swap=swap,change=shift.tolist(),winner=z.argmax(1).tolist(),
                    p=p[i,keys].tolist(),q=p[i,keys[i^1]].tolist()))
    return free,data

def generate(model,m,t,rows,b,arm,first,length):
    n=len(first)
    dev=first.device
    idx=torch.arange(n,device=dev)
    start=b['attention_mask'].sum(1)
    width=int(start.max())
    full=torch.full((n,width+length),t.pad_token_id,device=dev,dtype=torch.long)
    full[:,:width]=b['input_ids'][:,:width]
    full[idx,start]=first
    at=torch.arange(width+length,device=dev)
    for step in range(1,length):
        ids=full[:,:width+step]
        data=dict(input_ids=ids,attention_mask=(at[None,:width+step]<start[:,None]+step).long())
        z,_=apply(model,m,data,rows,arm,collect=False)
        full[idx,start+step]=z.argmax(1)
    ids=full.gather(1,start[:,None]+at[:length]).tolist()
    return dict(ids=ids,text=strings(t,ids))

def continuation(model,m,t,rows,b,arm,first,length):
    # If calibrated and raw first choices agree, their subsequent inputs are identical.
    n=len(rows)
    keys={}
    indices={k:[keys.setdefault((i,w),len(keys)) for i,w in enumerate(v)] for k,v in first.items()}
    ix,words=map(list,zip(*keys))
    seq=generate(model,m,t,[rows[i] for i in ix],{k:v[ix] for k,v in b.items()},arm,
                 torch.tensor(words,device=b['input_ids'].device),length)
    return dict(indices=indices,**seq)

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t=tokenizer(m,1)
    rows=build(m,t,spec['indices'])
    packets=pack(t,rows,dev)
    net=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.fork.txt')).open('x') as f:
        def emit(o):print(json.dumps(o,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(model=m,spec=spec,rows=rows))
        for i,arm in enumerate([None]+spec['arms']):
            z,report=probes(net,m,rows,packets,arm)
            packet=dict(arm=arm,probes=report)
            first=dict(raw=z.argmax(1).tolist())
            if arm is None:
                c=z
            else:
                lp=c.double().log_softmax(1)
                def kl(x):return (lp.exp()*(lp-x.double().log_softmax(1))).sum(1)
                y,a=scale(c,z,spec['dose'])
                first['matched']=y.argmax(1).tolist()
                packet.update(kl=kl(y).tolist(),raw_kl=kl(z).tolist(),alpha=a.tolist())
            packet['answers']=continuation(net,m,t,rows,packets['free'],arm,first,spec['length'])
            emit(packet)
            print(i,arm,'long sequences',len(packet['answers']['ids']),round(time.monotonic()-start,2),flush=True)
        emit(dict(complete=True))

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        torch.set_num_threads(1)
        spec=dict(indices=[0,2],length=3,dose=.15,arms=[dict(rule=['phase','early','branch',.22],
                   seed=17,withdraw=4,control='lag_8')])
        collect(m,spec,Path(sys.argv[2]),'cpu')
    else:collect(m,json.loads(Path(sys.argv[3]).read_text())[m],Path(sys.argv[2]))
