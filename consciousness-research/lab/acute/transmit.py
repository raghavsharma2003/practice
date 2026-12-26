"""Transfer one state into three prompts. Force no multiple-choice vocabulary."""
import json,sys,torch
from pathlib import Path
from model import tokenizer,load
from reuse import transmission,make
from measure import scale
from validate_phase import evidence

PANELS=[None,'self','other']

def check(t):
    for role in PANELS:
        s,r,items=make(t,'cpu',role)
        if role=='self':last=s,r
        if role=='other':
            for x,y in zip(last,[s,r],strict=True):
                assert torch.equal(x['attention_mask'],y['attention_mask'])
                assert ((x['input_ids']!=y['input_ids']).sum(1)==1).all()
        for j,item in enumerate(items):
            assert len(set(item['targets']))==4
            assert item['x']==3+j%4
            for k,idx in enumerate(item['targets']):
                donor=items[(j%16)^k]['x']
                assert int(t.decode([idx]))==donor+item['op']
    print('PASS donor and target decoding, role-token pairing',flush=True)

def stats(trials):
    w=torch.tensor([x['winner'] for x in trials])
    a=torch.tensor([x['answer'] for x in trials])
    assert w.shape==a.shape==(5,48)
    z=(w==a).view(5,3,16)
    return dict(accuracy=z.float().mean(2).tolist(),each=z.all(0).float().mean(1).tolist(),
                joint=z.all(0).all(0).float().mean().item())

@torch.inference_mode()
def collect(m,spec,folder,device):
    t=tokenizer(m,1)
    check(t)
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    model=load(m,1,device)
    records=[]
    for role in PANELS:
        q,c=transmission(model,m,t,device,role=role)
        items,z=transmission(model,m,t,device,spec['rule'],role)
        assert items==q
        adjusted=[]
        for a,b in zip(c,z,strict=True):
            v,alpha=scale(a,b,spec['dose'])
            lp=a.double().log_softmax(1)
            kl=(lp.exp()*(lp-v.log_softmax(1))).sum(1)
            assert abs(kl-spec['dose']).max()<1.e-6
            adjusted.append((v,kl.tolist(),alpha.tolist()))
        data=dict(clean=evidence(q,c),raw=evidence(q,z),matched=evidence(q,[x[0] for x in adjusted]))
        result={k:stats(v) for k,v in data.items()}
        records.append(dict(role=role,items=q,**data,dose=[x[1] for x in adjusted],
                            alpha=[x[2] for x in adjusted],summary=result))
        print(m,role,[(k,v['joint'],v['each']) for k,v in result.items()],flush=True)
        del c,z,adjusted
    (folder/(m+'.transmit.txt')).write_text(json.dumps(dict(spec=spec,panels=records),allow_nan=False)+'\n')

if __name__=='__main__':
    m=sys.argv[1]
    if len(sys.argv)==2:check(tokenizer(m,1))
    else:collect(m,json.loads(Path(sys.argv[3]).read_text())[m],Path(sys.argv[2]),'cuda')
