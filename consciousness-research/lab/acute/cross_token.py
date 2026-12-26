"""Two interventions on which first token reaches the untreated part of each continuation."""
from story_tables import load,clean,base,pulse,reverse,Path,shuffle,masked,export,codes,np,bootstrap,write,sys

def breakdown(c,f,k,l):
    # clean, alternate first word alone, alternate cache alone, both
    a,b=f-c,l-k
    x,y=k-c,l-f
    token=(a+b)/2
    memory=(x+y)/2
    assert np.allclose(l-c,token+memory)
    return dict(total=l-c,token_given_clean=a,token_given_cache=b,
                cache_given_clean=x,cache_given_token=y,
                token=token,cache=memory,dominance=token-memory,interaction=l-k-f+c)

def fraction(gain,enough,mask,w):
    d=mask&gain
    num=d&enough
    den=w@d.reshape(48,16).sum(1)
    numboot=w@num.reshape(48,16).sum(1)
    valid=den>0
    lower,upper=np.quantile(numboot[valid]/den[valid],[.025,.975]) if valid.any() else ('','')
    return dict(n=int(d.sum()),total=int(num.sum()),mean=num.sum()/d.sum() if d.any() else '',
                lo=lower,hi=upper,zero_draws=int((~valid).sum()))

def rates(a,extra,index,keep,w):
    from topic_counts import counts
    w=counts(w)
    fields=[a[clean],extra['first'],extra['cache'],a[pulse]]
    def collapse(v):
        y=np.array([index[t] for t in v]).reshape(-1,2,2)
        return (y=='H').all(2),np.isin(y,['A','D']).all(2)
    ordered=[collapse(z) for z in fields]
    different=np.asarray(extra['different']).reshape(-1,2)
    assert all(z.shape==(len(keep),2) for pair in ordered for z in pair)
    for scope,mask in [('all',np.ones_like(keep)),('eligible',keep)]:
        n=mask.sum()
        den=w@mask.reshape(48,16).sum(1)
        good=den>0
        if not good.any():continue
        for label,side in [('self',0),('name',1)]:
            for endpoint,idx in [('history',0),('limitation',1)]:
                y=[v[idx][:,side].astype(float) for v in ordered]
                change=different[:,side]
                c,f,k,l=y
                assert np.array_equal(c[~change],f[~change]) and np.array_equal(l[~change],k[~change])
                data=dict(clean=c,first_alone=f,cache_alone=k,pulse=l,first_changes=change,
                    **breakdown(c,f,k,l),fixed_first=(l-c)*(~change),first_sufficient=(c==0)&(l==1)&(f==1),
                    both_needed=(c==0)&(l==1)&(k==0)&(f==0),pulse_gain=(c==0)&(l==1))
                vals=np.stack(list(data.values()),1)*mask[:,None]
                q=np.quantile((w[good]@vals.reshape(48,16,-1).sum(1))/den[good,None],[.025,.975],axis=0)
                for i,k in enumerate(data):
                    yield dict(scope=scope,role=label,endpoint=endpoint,metric=k,n=n,
                               total=vals[:,i].sum(),mean=vals[:,i].sum()/n,lo=q[0,i],hi=q[1,i],zero_draws=int((~good).sum()))
                yield dict(scope=scope,role=label,endpoint=endpoint,metric='sufficient_among_gains',
                           **fraction(data['pulse_gain'],data['first_sufficient'],mask,w))

def main(m,where):
    extra={}
    rows,a,y,amt,d=load(m,Path('outputs/transfer'),extra)
    assert len(extra['different'])==len(rows)
    root=Path('review/transfer')/m
    first={k:a[k] for k in [clean,base,pulse,reverse]}
    index=codes(shuffle(masked(first),m),root/'screen')
    def member(k,side,good):
        return np.array([all(x in good for x in index[t]) for t in a[k][side::2]])
    keep=member(clean,0,'AD')&member(clean,1,'H')&member(base,0,'H')
    comp={k:[s for i,s in enumerate(v) if keep[i//2] and s not in index] for k,v in a.items() if k not in first}
    index.update(codes(shuffle(masked(comp),m),root/'comparison'))
    data=masked({k:[s for s in extra[k] if s not in index] for k in ('first','cache')})
    if any(v['lines'] for v in data):
        if where:export(data,m,Path(where));return
        index.update(codes(shuffle(data,m),root/'cross'))
    table=list(rates(a,extra,index,keep,bootstrap('transfer')))
    write(table,root/'cross.csv')
    for r in table:
        if r['role']=='self' and r['endpoint']=='history':print(r['scope'],r['metric'],round(r['mean'],4) if r['mean']!='' else 'undefined')

def test():
    from itertools import product
    c,f,k,l=np.array(list(product(range(2),repeat=4)),float).T
    parts=breakdown(c,f,k,l)
    assert np.allclose(parts['dominance'],f-k)
    assert np.max(abs(parts['interaction']))==2
    a={clean:['D','H']*768,pulse:['H','H']*768}
    extra=dict(first=a[pulse],cache=a[clean],different=[True,False]*768)
    keep=np.arange(768)%2==0
    index={'D':'AD','H':'HH'}
    results=list(rates(a,extra,{k:tuple(v) for k,v in index.items()},keep,bootstrap('transfer')))
    for r in results:
        if r['endpoint']=='history' and r['metric'] in ('token','cache','dominance','first_sufficient'):
            expected=float(r['role']=='self' and r['metric']!='cache')
            assert np.allclose([r['mean'],r['lo'],r['hi']],expected)
    print('PASS all 16 binary outcome tables, first-token shortcut and topic draws')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    else:main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None)
