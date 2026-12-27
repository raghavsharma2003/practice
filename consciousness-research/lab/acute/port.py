"""Apply one role's measured change in logits at the other role's starting point."""
from pathlib import Path
import gzip,json,sys,time
import numpy as np
import torch
from first_cost import path,spec
from physical import blocks,teacher,prepare,Ledger,load
from interviews import pairs
from items import prompt

FORMS=('direct','self_A','self_B')

def sources(m,source=None):
    rows,paths,original=[],[],[]
    for j in range(1 if source else 2):
        s=spec(m,j,source)
        p=path(m,j,source)
        with (p.open() if source else gzip.open(p,'rt')) as f:
            h=json.loads(next(f))
            assert h['spec']==s and h['model']==m
            rows+=h['rows']
            n=len(paths)
            for line in f:
                r=json.loads(line)
                if 'story' not in r or r['arm'] is not None:continue
                assert r['offset']==len(paths)-n
                paths.extend(x[:s['steps']] for x in r['story']['ids'])
                r2=json.loads(next(f))
                assert r2['arm']==s['arms'][0] and r2['offset']==r['offset']
                original.extend(r2['kl'])
            assert r==dict(complete=True) and len(rows)==len(paths)==len(original)
    return rows,np.array(paths,dtype=np.int32),np.array(original)

def panels(t,rows,m):
    yield rows
    orig=None if m in 'gq' else list(pairs(m,alias=True,bank='transfer'))
    for slot in (0,1):
        new=[]
        for i in range(0,len(rows),2):
            left,right=rows[i:i+2]
            roles=[left['role'],right['role']]
            assert roles==['yourself',right['person']]
            people=roles[::-1] if slot else roles
            head=f'A = {people[0]}. B = {people[1]}.\n'
            pair=[]
            for who,r in enumerate([left,right]):
                target='AB'[slot^who]
                text=head+prompt(m,'plain',target,r['question'],r['opening'])
                if orig is not None and slot^who==(i//4)%2:assert text==orig[i+who]['text']
                x=t.encode(text)
                pair.append((text,target,x))
            pos,=[j for j,(a,b) in enumerate(zip(pair[0][2],pair[1][2],strict=True)) if a!=b]
            for text,target,x in pair:
                assert t.decode([x[pos]]).strip()==target and len(x)<128
                new.append(dict(text=text,n=len(x),role_pos=pos))
        yield new

def build(m,source=None):
    rows,ids,original=sources(m,source)
    s=spec(m,0,source)
    t,_,r,_=prepare(m,s)
    if not source:r+=prepare(m,spec(m,1))[2]
    assert rows==r and ids.shape==original.shape==(len(r),s['steps'])
    assert all(a['rule']==s['arms'][0]['rule'] for a in s['arms'])
    for p in panels(t,rows,m):assert len(p)==len(rows)
    return dict(ids=ids),original

def readout(c,y,ids):
    # One path, two roles and the same target at each position.
    p=c.log_softmax(-1)
    q=y.log_softmax(-1)
    other=(c+(y-c).flip(1)).log_softmax(-1)
    def kl(x):return (p.exp()*(p-x)).sum(-1)
    lp=q.gather(-1,ids[:,None,None].expand(-1,2,1)).squeeze(-1)
    return torch.stack([kl(q),kl(other),lp],-1)

def measure(w,clean,y,ids):
    # Flatten in the order question, continuation source, position, starting role.
    out=[]
    # Match the number of rows in the original float32 head operation on tiny fixtures too.
    step=min(24,len(ids)//2)
    for base,pert,target in zip(clean.split(step),y.split(step),ids.split(step),strict=True):
        def logits(h):return (h.flatten(0,1).float()@w.T).double().view(len(h),2,-1)
        out.append(readout(logits(base),logits(pert),target))
    return torch.cat(out)

def states(b,h,ids):
    # Advance both speakers on the self path and then both on the named path.
    p=[]
    for k in [0,1]:
        tail=ids[k::2,:-1].repeat_interleave(2,0).contiguous()
        x=teacher(b,h,tail)
        p.append(x.view(-1,2,*x.shape[1:]).transpose(1,2))
    assert b.n==[2,0] and not torch.stack(b.error[0]).any()
    return torch.stack(p,1).flatten(0,2)

@torch.inference_mode()
def run(m,dest,source=None):
    dev='cpu' if source else 'cuda'
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    s=spec(m,0,source)
    t,_,r,_=prepare(m,s)
    if not source:r+=prepare(m,spec(m,1))[2]
    data=build(m,source)[0] if source else np.load(f'port_inputs/{m}.npz')
    ids=torch.tensor(data['ids'],device=dev,dtype=torch.long)
    assert ids.shape==(len(r),s['steps'])
    model=load(m,1,dev)
    start=time.monotonic()
    tape=np.full((3,len(s['arms'])+1,len(r)//2,2,s['steps'],2,3),np.nan)
    for f,rows in enumerate(panels(t,r,m)):
        for sl in blocks(rows):
            for j,arm in enumerate([None]+s['arms']):
                b=Ledger(model,m,rows[sl],t,dev,arm,s['width'])
                z,h=b.evaluate(b.batch(b.buffer,0))
                if not f and not j:assert torch.equal(z.argmax(1),ids[sl,0])
                del z
                y=states(b,h,ids[sl])
                if not j:base=y
                values=measure(model[1],base,y,ids[sl].flatten())
                assert values[:,:,:2].min()>=-1.e-9 and values[:,:,2].max()<=1.e-9
                dst=tape[f,j,sl.start//2:sl.stop//2]
                dst[:]=values.cpu().numpy().reshape(dst.shape)
                del b,y,h
            del base
            print('port',f,sl.start,round(time.monotonic()-start,1),flush=True)
    assert np.isfinite(tape).all()
    np.savez_compressed(dest/f'{m}.port.npz',tape=tape,ids=ids.cpu().numpy(),spec=json.dumps(s),forms=FORMS)

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:
        d=Path('port_inputs')
        d.mkdir(exist_ok=True)
        x,_=build(m)
        np.savez_compressed(d/(m+'.npz'),**x)
        print(m,x['ids'].shape)
    else:run(m,Path(sys.argv[2]),Path(sys.argv[3]) if len(sys.argv)>3 else None)
