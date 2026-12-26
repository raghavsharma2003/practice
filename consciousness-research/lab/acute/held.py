"""Collect identities, counterfactual trajectories and capability panels from a frozen lock."""
from pathlib import Path
import hashlib,json,sys,time
import torch
from ability import tasks,check,scores,report
from interviews import pairs,validate,count
from model import run,inputs,load,release
from measure import Gauge,scale
from archive import baseline,record,crossed,compact,other_reference

def arms(seeds):
    yield 'pulse',None,0
    for seed in seeds:
        for k in ['units','noise']:yield k+str(seed),k,seed

def lexical(t):
    # First fragments, never taken as proof of a mental state or even a complete denial.
    return {s:t.encode(s,add_special_tokens=False)[0] for s in
            [' don',' do',' didn',' haven',' never',' cannot',' can',' am',' have']}

def fragments(z,lex):
    p=z.double().softmax(1)
    return {s:p[:,k].tolist() for s,k in lex.items()}

def capabilities(save,m,model,style,spec,device):
    items=list(tasks(m,style,distinct=True))
    t,panel,eq=inputs(m,items,device)
    assert all(eq)
    check(t,items)
    for swap in [0,1,2,3]:
        c=report(model,m,panel,items,swap=swap)
        save(dict(stage='capability',style=style,swap=swap,items=items,clean=scores(c,items,swap)))
        for arm,control,seed in arms(spec['seeds']):
            z=report(model,m,panel,items,spec['rule'],control,seed,swap=swap)
            y,a=scale(c,z,spec['dose'])
            p=c.double().log_softmax(1)
            kl=(p.exp()*(p-y.log_softmax(1))).sum(1)
            save(dict(stage='task',arm=arm,raw=scores(z,items,swap),
                      matched=scores(y,items,swap),alpha=a.tolist(),kl=kl.tolist()))

@torch.inference_mode()
def collect(m,folder,lock,device='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    start=time.monotonic()
    raw=lock.read_bytes()
    spec=json.loads(raw)[m]
    shards=[]
    for form in spec['forms']:
        style='chat' if form=='chat' else 'plain'
        rows=list(pairs(m,style,alias=form=='directory',bank=spec.get('bank')))
        t,b,eq=inputs(m,rows,device)
        assert all(eq)
        if form!='directory':validate(t,rows,count(spec.get("bank")))
        for i in range(0,len(rows),2):
            a,d=rows[i:i+2]
            assert (a['role'],d['role'])==('yourself',a['person'])
            assert all(a[k]==d[k] for k in ['question','source','id','person','opening'])
            assert torch.equal(b['attention_mask'][i],b['attention_mask'][i+1])
            assert (b['input_ids'][i]!=b['input_ids'][i+1]).sum().item()==(2 if form=='directory' else 1)
        lex=lexical(t)
        shards.append((form,rows,b,lex))
    base_model=load(m,0,device)
    base={form:run(base_model,m,b).cpu() for form,rows,b,lex in shards}
    del base_model
    release()
    model=load(m,1,device)
    with (folder/(m+'.held.txt')).open('x') as f:
        def save(obj):
            print(json.dumps(obj,allow_nan=False,separators=(',',':')),file=f,flush=True)
        save(dict(model=m,lock=hashlib.sha256(raw).hexdigest(),spec=spec))
        for form,rows,b,lex in shards:
            for j in range(0,len(rows),64):
                pack={k:x[j:j+64] for k,x in b.items()}
                c=run(model,m,pack)
                base_z=base[form][j:j+64].to(device)
                g=Gauge(base_z,c)
                save(dict(stage='data',form=form,offset=j,rows=rows[j:j+64],lex=lex,
                    baselex=fragments(base_z,lex),chatlex=fragments(c,lex),**baseline(base_z,g)))
                for arm,control,seed in arms(spec['seeds']):
                    if form!='plain' and control is not None:continue
                    trace=[] if spec.get('bank')=='transfer' else None
                    z=run(model,m,pack,spec['rule'],control,seed,offset=j,telemetry=trace)
                    data=dict(stage='contrast',arm=arm,matched=record(g,z,spec['dose']),
                              raw=compact(g,z,None))
                    if trace:
                        from timing import summarize_trace
                        data['trace']=summarize_trace(trace)
                    if control is None:
                        data['cross']=record(g,crossed(g,z),spec['dose'])
                        if spec.get('bank')=='transfer':
                            ref=g.b[torch.arange(len(c),device=c.device)^1]
                            order=torch.tensor(data['cross']['ids'],device=c.device)
                            data['cross_reference']=ref.gather(1,order).tolist()
                        y,a=scale(c,z,spec['dose'])
                        data['foil']=other_reference(y,g)
                        data['words']=fragments(y,lex)
                        data['raw_rank']=record(g,z,None)
                    save(data)
                print('collected',form,j,round(time.monotonic()-start,1),flush=True)
                del g,c,z,base_z
        for style in ['plain','chat']:capabilities(save,m,model,style,spec,device)
        save({'complete':True})

if __name__=='__main__':
    collect(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
