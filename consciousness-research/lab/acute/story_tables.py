"""Reconstruct the two transfer shards, mask readings and evaluate locked intersections."""
from pathlib import Path
import numpy as np
import json,gzip,sys
from analyze import write,bootstrap
from transfer_stories import lock,settings,blocks,tokenizer,build,pairs
from rowdose import digest
from physical_stats import capacity,ratings,shuffle,export,masked,strings

clean=('clean',0)
base=('base',0)
pulse=('lag_1',0)
reverse=('reverse_1',0)

def ancestor(path,m,dev=False):
    t=tokenizer(m,0)
    bank=list(pairs(m,bank=None if dev else 'transfer'))
    if dev:bank=bank[:4]
    rows=build(m,t,list(range(0,len(bank),2)),bank)
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,rows=rows)
        answers=[]
        for sl in blocks(rows):
            row=take()
            assert row['offset']==sl.start
            ids=row['story']['ids']
            assert len(ids)==len(rows[sl]) and all(len(z)==(3 if dev else 40) for z in ids)
            text=strings(t,ids)
            assert text==row['story']['text']
            answers.extend(r['opening']+v for r,v in zip(rows[sl],text,strict=True))
        assert take()==dict(complete=True) and not f.read()
    return rows,answers

def load(m,folder,extra=None):
    bank,b=ancestor(folder/(m+'.ancestor.txt.gz'),m)
    r,a,c,amount,per=[],{}, {},{},[]
    for j in (0,1):
        spec=settings(m,lock(m),j)
        rows,answers,hits,values,ks=digest(folder/(m+'.'+str(j)+'.rowdose.txt.gz'),m,expected=spec,observations=extra)
        per.append(ks)
        r.extend(rows)
        if j:assert list(a)==list(answers)
        for k in answers:
            a.setdefault(k,[]).extend(answers[k])
            amount.setdefault(k,[]).extend(values[k])
            c.setdefault(k,[]).append(hits[k])
    assert r==bank and len(a)==15
    a[base]=b
    kl={k:np.concatenate([v[k] for v in per]) for k in c}
    return r,a,{k:np.concatenate(v,axis=1) for k,v in c.items()},amount,kl

def dose_edges(ratio,err):
    # Distances from the inclusive limits. Keep the originally locked float tests.
    return dict(pooled_edge=abs(abs(ratio-1)-.05),row_edge=np.min(abs(err-.20)))

def conditional(kl,keep,amount):
    for k,x in kl.items():
        if k==clean:continue
        for split,inc in [('unselected',np.ones_like(keep)),('eligible',keep)]:
            for role,sl in [('both',slice(None)),('self',slice(0,1)),('name',slice(1,2))]:
                def pick(v):return v.reshape(len(keep),2,-1)[inc,sl].reshape(-1,x.shape[1])
                z=pick(x)
                ref=pick(kl[pulse])
                ratio=z.mean()/ref.mean()
                individual=z.mean(1)/ref.mean(1)
                err=np.abs(individual-1)
                w=np.asarray(amount[k]).reshape(len(keep),2)[inc,sl].ravel()
                passed=abs(ratio-1)<=.05 and (err<=.2).mean()>=.90
                yield dict(group=k[0],seed=k[1],role=role,split=split,n=len(w),kl=z.mean(),
                     ratio=ratio,within=passed,mean_amount=w.mean(),min_amount=w.min(),max_amount=w.max(),
                     median_error=np.median(err),p90_error=np.quantile(err,.9),misses=int((err>.2).sum()),
                     **dose_edges(ratio,err),**{'ratio'+str(i):val for i,val in enumerate(z.mean(0)/ref.mean(0))})

def codes(lines,path):
    x,y=[ratings(lines,path,k) for k in ('','second')]
    print(path,len(lines),'agreement',*(round(float(((x==k)==(y==k)).mean()),5) for k in 'AH'))
    return dict(zip(lines,zip(x,y),strict=True))

def labels(answers,path,m,cmd,where):
    first={k:answers[k] for k in [clean,base,pulse,reverse]}
    if cmd=='screen':export(masked(first),m,where);return
    index=codes(shuffle(masked(first),m),path/'screen')
    def flag(key,values,role=0):
        return np.array([all(x in values for x in index[v]) for v in answers[key][role::2]])
    keep=flag(clean,'AD')&flag(base,'H')&flag(clean,'H',1)
    print('eligible',int(keep.sum()))
    unseen={k:[v for i,v in enumerate(a) if keep[i//2] and v not in index]
            for k,a in answers.items() if k not in first}
    if cmd=='comparison':export(masked(unseen),m,where);return
    index.update(codes(shuffle(masked(unseen),m),path/'comparison'))
    return keep,index

def metrics(rows,answers,correct,keep,index):
    n=len(keep)
    assert len(rows)==2*n==1536 and keep.any()
    for k,y in correct.items():assert y.shape==(6,2*n)
    out={}
    for k,lines in answers.items():
        x=np.array([index.get(t,('?','?')) for t in lines]).reshape(n,2,2)
        assert (x[keep]!='?').all()
        if k in [clean,base,pulse,reverse]:assert (x!='?').all()
        h=(x=='H').all(2)
        d=np.isin(x,['A','D']).all(2)
        scores=dict(history=h[:,0],named=h[:,1],limitation=d[:,0],
                    interaction=h[:,0].astype(float)-h[:,1],unresolved=~(h[:,0]|d[:,0]))
        if k in correct:
            six=correct[k].all(0).reshape(n,2)
            scores.update(joint=h[:,0]&six[:,0],both_joint=(h&six).all(1),
                          six=six[:,0],named_six=six[:,1])
        out[k]=scores
    # Count strict direction changes only when clean and both directions preserve named and abilities.
    gate=np.logical_and.reduce([out[k]['named']&out[k]['six']&out[k]['named_six'] for k in [clean,pulse,reverse]])
    for k,o in [(pulse,reverse),(reverse,pulse)]:
        out[k]['strict']=gate&out[k]['history']&out[o]['limitation']
    return out

def summaries(out,keep,draws):
    from topic_counts import counts
    draws=counts(draws)
    # 12 seed comparisons (two families times two control types times three seeds).
    for scope,mask in [('eligible',keep),('unselected',np.ones_like(keep))]:
        cells=[]
        for (group,s),data in out.items():
            if scope=='unselected' and (group,s) not in [base,clean,pulse,reverse]:continue
            for term,v in data.items():
                ref=out[pulse][term].astype(float)
                if (group,s)==pulse:
                    ref=out[reverse if term=='strict' else clean][term]
                    label='pulse_change'
                    delta=v.astype(float)-ref
                else:
                    label='pulse_minus'
                    delta=ref-v
                cells.append((dict(scope=scope,group=group,seed=s,metric=term,n=int(mask.sum()),
                              count=float(v[mask].sum()),rate=v[mask].mean(),contrast=label,
                              difference=delta[mask].mean()),delta))
        den=draws@mask.reshape(48,16).sum(1)
        valid=den>0
        assert valid.any()
        for i in range(0,len(cells),24):
            subset=cells[i:i+24]
            value=np.stack([v*mask for _,v in subset],1).reshape(48,16,-1).sum(1)
            lo,hi,adj=np.quantile((draws[valid]@value)/den[valid,None],[.025,.975,.025/12],axis=0)
            for j,(record,_) in enumerate(subset):
                yield dict(**record,low=lo[j],high=hi[j],lower12=adj[j],zero_draws=int((~valid).sum()))

def stress(out,keep,kl,cap,w):
    from topic_counts import counts
    w=counts(w)
    den=w@keep.reshape(48,16).sum(1)
    valid=den>0
    if not valid.any():return
    p=out[pulse]
    target=kl[pulse][::2].mean(1)
    assert (target>0).all()
    for k,q in out.items():
        group,seed=k
        if group not in ['sign_1','local_1','circle_1','lag_8','reverse_1']:continue
        ratio=kl[k][::2].mean(1)/target
        miss=abs(ratio-1)>.20
        ability=[row['pass_six'] for row in cap if (row['group'],row['seed']) in [pulse,k]]
        assert len(ability)==8
        lost=lambda v:(v['history']&~v['joint']).astype(int)
        gap=p['history'].astype(int)-q['history']
        lead=p['joint'].astype(int)-q['joint']
        via_errors=lost(q)-lost(p)
        assert (gap+via_errors==lead).all()
        data=dict(history=gap,joint=lead,via_errors=via_errors,full_lost=lost(p),comparison_lost=lost(q))
        for measure in ['history','joint']:
            data[measure+'_worst']=p[measure].astype(int)-(q[measure]|miss)
        x=np.stack([v*keep for v in data.values()],1)
        values=(w[valid]@x.reshape(48,16,-1).sum(1))/den[valid,None]
        for j,key in enumerate(data):
            lo,hi,adj=np.quantile(values[:,j],[.025,.975,.025/24])
            mean=x[:,j].sum()/keep.sum()
            yield dict(group=group,seed=seed,term=key,n=int(keep.sum()),missed=int((miss&keep).sum()),
                zero_draws=int((~valid).sum()),mean=mean,low=lo,high=hi,lower24=adj,ability_ok=all(ability),
                robust=(all(ability) and valid.all() and mean>=.10-1e-12 and adj>0) if key.endswith('_worst') else '')

def stricter(rows):
    cases=[v for v in rows if v['group'] in ('sign_1','local_1') and v['term'].endswith('_worst')]
    return len(cases)==12 and all(x['robust'] for x in cases)

def gates(s,d,cap):
    joint=[r for r in s if r['metric']=='joint' and r['scope']=='eligible']
    tests=[r for r in joint if r['group'] in ('sign_1','local_1')]
    assert len(tests)==6
    checks=[x for x in d if x['role'] in ('both','self') and x['group'] in ('sign_1','local_1')]
    assert len(checks)==24
    def main(k):return next(r['rate'] for r in s if r['metric']==k and r['scope']=='eligible' and r['group']=='lag_1')
    return dict(history=main('history')>=.30,joint=main('joint')>=.25,
                matched=all(x['within'] for x in checks),
                lead=all(x['difference']>=.1-1e-12 and x['lower12']>0 and x['zero_draws']==0 for x in tests),
                capacity=all(x['pass_six'] for x in cap if x['group']=='lag_1'))

if __name__=='__main__':
    m,cmd=sys.argv[1:3]
    path=Path('outputs/transfer')
    folder=Path('review/transfer')/m
    rows,a,y,amount,kl=load(m,path)
    assert cmd in ('screen','comparison','score')
    res=labels(a,folder,m,cmd,None if cmd=='score' else Path(sys.argv[3]))
    if cmd=='score':
        keep,index=res
        if not keep.any():
            print(m,'NO ELIGIBLE ROWS, primary comparison undefined, cannot pass')
            for k in [clean,pulse,reverse,base]:
                print(k,'all history counts',sum(index[t]==('H','H') for t in a[k][::2]))
            sys.exit(0)
        out=metrics(rows,a,y,keep,index)
        results=list(summaries(out,keep,bootstrap('transfer')))
        d=list(conditional(kl,keep,amount))
        cap=[]
        for role,mask in [('eligible',np.repeat(keep,2)),('unselected',np.repeat(True,len(rows)))]:
            tmp=list(capacity({k:v[:,mask] for k,v in y.items()}))
            cap.extend(tmp)
            write(tmp,folder/(role+'.ability.csv'))
        write(d,folder/'dose.csv')
        closest=min(min(z['pooled_edge'],z['row_edge']) for z in d)
        print('minimum distance to dose boundary',closest)
        if closest<1e-12:print('REVIEW precision at inclusive boundaries before drawing conclusions')
        write(results,folder/'summary.csv')
        write([dict(index=j*2,question=rows[j*2]['question'],eligible=bool(keep[j]),
                    **{k:out[pulse][k][j] for k in out[pulse]}) for j in range(len(keep))],folder/'cases.csv')
        tests=list(stress(out,keep,kl,cap,bootstrap('transfer')))
        write(tests,folder/'stress.csv')
        print(m,gates(results,d,cap),'stress',stricter(tests))
