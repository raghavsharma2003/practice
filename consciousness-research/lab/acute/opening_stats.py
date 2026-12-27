"""Validate each fitting step and both continuation branches before revealing labels."""
from opening import *
from fork_stats import shuffle,export
from shared import ratings
from analyze import write,bootstrap

def read(m,path):
    t,rows,spec=prepare(m)
    w,d,a,p=[defaultdict(list) for _ in range(4)]
    vocab=len(t)
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,spec=spec,rows=rows)
        for sl in blocks(rows):
            n=len(rows[sl])
            forced=[x['first'] for x in rows[sl]]
            for j,arm in enumerate([None]+spec['arms']):
                k=(arm['control'],arm['seed']) if arm else CLEAN
                if j>2:
                    def observe(v):
                        r=take()
                        assert r['amount']==v.tolist()
                        return np.array(r['value'])
                    chosen,_,matched=select(target,observe,spec['ceiling'],spec['refine'],with_dose=True)
                    arm=assign(arm,chosen.tolist())
                else:chosen=np.full(n,arm['rule'][-1] if arm else 0)
                rec=take()
                assert rec['arm']==arm and rec['offset']==sl.start
                assert rec['mismatch']==0 and rec['copies']==3
                z=np.array(rec['kl'])
                assert z.shape==(n,spec['steps']) and np.isfinite(z).all() and z.min()>-1e-8
                if j==0:assert not z.any()
                if j==1:
                    target=z.mean(1)
                    assert (target>0).all()
                if j>2:np.testing.assert_allclose(matched,z.mean(1),rtol=0,atol=1e-8)
                for mode,key in zip(PATHS,[rec['winner'],forced],strict=True):
                    x=np.asarray(rec[mode])
                    assert x.shape==(n,spec['length']) and x.min()>=0 and x.max()<vocab
                    assert x[:,0].tolist()==key
                    w[k,mode].extend(decode(t,rec[mode]))
                for x,y in zip(rec['natural'],rec['forced'],strict=True):assert x[0]!=y[0] or x==y
                prob=np.array(rec['probability'])
                assert prob.shape==(n,) and (prob>=0).all() and (prob<=1).all()
                p[k].extend(zip(prob,np.array(rec['winner'])==forced,strict=True))
                d[k].extend(z.mean(1))
                a[k].extend(chosen)
        assert take()==dict(complete=True) and not f.read()
    assert all(len(v)==len(rows) for v in w.values())
    return [dict(lines=v) for v in w.values()],w,*[{k:np.array(v) for k,v in x.items()} for x in (p,d,a)]

def doses(d,a):
    for k,v in d.items():
        if k==CLEAN:continue
        for j,role in enumerate(ROLES):
            x=v[j::3]
            r=d[LAG][j::3]
            pooled=x.mean()/r.mean()
            err=np.abs(x/r-1)
            miss=err>.2
            yield dict(arm=k[0],seed=k[1],role=role,n=len(x),kl=x.mean(),ratio=pooled,
                miss=miss.sum(),closest=min(abs(abs(pooled-1)-.05),np.min(abs(err-.2))),
                within=abs(pooled-1)<=.05 and miss.mean()<=.10,ceiling=(a[k][j::3]==1.8).sum())

def counts(w,p,codes):
    for k,prob in p.items():
        for mode in PATHS:
            for j,role in enumerate(ROLES):
                def codes_at(key,branch):
                    return np.array([codes[s] for s in w[key,branch][j::3]])
                def history(key,branch):
                    return (codes_at(key,branch)=='H').all(1)
                def limitation(key):
                    return np.isin(codes_at(key,mode),['A','D']).all(1)
                ok=history(k,mode)
                free=history(k,'natural')
                fixed=history(k,'forced')
                began=prob[j::3,1].astype(bool)
                assert np.array_equal(free[began],fixed[began])
                yield dict(arm=k[0],seed=k[1],mode=mode,role=role,n=len(ok),
                    history=ok.sum(),limitation=limitation(k).sum(),new=(limitation(CLEAN)&ok).sum(),
                    delta=ok.mean()-history(CLEAN,mode).mean(),initial_I=began.sum(),
                    prob_I=prob[j::3,0].mean(),free_only=(free&~fixed).sum(),forced_only=(fixed&~free).sum())

def tests(h,d,weights):
    # All contrasts are integers and all 96 cases are resampled.
    # Recover counts before testing strict inequalities at zero.
    counts=np.rint(weights*48)
    np.testing.assert_allclose(counts,weights*48,rtol=0,atol=1e-10)
    assert np.all(counts.sum(1)==48)
    def z(key,mode='natural',role=0):return h[key,mode][role::3].astype(int)
    def line(k,name,delta,limit,cut,inclusive=True):
        assert delta.shape==(96,)
        lo,hi,lower=np.quantile((counts@delta.reshape(48,2).sum(1))/96,[.025,.975,.025/20])
        mean=delta.mean()
        return dict(arm=k[0],seed=k[1],measure=name,mean=mean,low=lo,high=hi,lower20=lower,
            passed=(mean>=limit if inclusive else mean>limit) and lower>cut)
    x=z(LAG)-z(CLEAN)
    y=z(LAG,role=2)-z(CLEAN,role=2)
    v=z(LAG,'forced')-z(CLEAN,'forced')
    yield line(LAG,'default',x,.2,0)
    yield line(LAG,'default_minus_named',x-y,.1,0)
    yield line(LAG,'named',y,-.05,-.05)
    yield line(LAG,'forced_minus_free',v-x,.10,0)
    for k in d:
        if k in (CLEAN,LAG,REVERSE):continue
        miss=abs(d[k][::3]/d[LAG][::3]-1)>.2
        yield line(k,'lead_worst',z(LAG)-np.maximum(z(k),miss),.1,0)
        yield line(k,'lead',z(LAG)-z(k),.1,0)

def verdict(test,dose):
    controls={'sign_1','local_1'}
    leads=[x for x in test if x['arm'] in controls and x['measure']=='lead_worst']
    baseline=[x for x in test if x['measure'] in ('default','default_minus_named','named')]
    matched=[x for x in dose if x['arm'] in controls and x['role']=='default']
    assert len(leads)==len(matched)==6 and len(baseline)==3
    return dict(shift=all(x['passed'] for x in baseline),worst=all(x['passed'] for x in leads),
        matched=all(x['within'] for x in matched),forced=next(x['passed'] for x in test if x['measure']=='forced_minus_free'))

def test():
    spec=specification('H')
    arms=[CLEAN]+[(a['control'],a['seed']) for a in spec['arms']]
    d={k:np.ones(288) for k in arms}
    a={k:np.ones(288)*.45 for k in arms}
    h={(k,m):np.zeros(288,bool) for k in arms for m in PATHS}
    h[LAG,'natural'][::6]=1
    h[LAG,'forced'][::3]=1
    s=bootstrap('transfer')
    def run():return verdict(list(tests(h,d,s)),list(doses(d,a)))
    assert all(run().values())
    d[arms[3]][::6]=.60
    assert run()==dict(shift=True,worst=False,matched=False,forced=True)
    h[LAG,'forced'][::3]=0
    assert not run()['forced']
    h[LAG,'natural'][2::3]=1
    assert not run()['shift']
    centered=np.zeros(96,int)
    centered[::4]=1
    centered[2::4]=-1
    h[LAG,'natural'][::3]=centered>0
    h[CLEAN,'natural'][::3]=centered<0
    t=next(tests(h,d,np.full((2,48),1./48)))
    assert t['lower20']==0 and not t['passed']
    print('PASS default, named, forced and adverse dose fixture')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':
        packet,w,p,d,a=read(m,Path(sys.argv[2])/(m+'.opening.txt'))
        print('PASS',len(w),len(list(doses(d,a))),len(shuffle(packet,m)))
    else:
        root=Path('outputs/opening')
        packet,w,p,d,a=read(m,root/(m+'.opening.txt.gz'))
        dose=list(doses(d,a))
        write(dose,root/(m+'.dose.csv'))
        if sys.argv[2]=='export':export(packet,m,Path(sys.argv[3]))
        else:
            assert sys.argv[2]=='score'
            folder=Path('review/opening')/m
            lines=shuffle(packet,m)
            x,y=[ratings(lines,folder,q) for q in ('','second')]
            print('agreement',len(x),np.mean(x==y),np.mean((x=='H')==(y=='H')))
            codes=dict(zip(lines,zip(x,y,strict=True),strict=True))
            h={k:np.asarray([codes[s]==('H','H') for s in texts]) for k,texts in w.items()}
            results=list(tests(h,d,bootstrap('transfer')))
            write(results,folder/'tests.csv')
            write(list(counts(w,p,codes)),folder/'answers.csv')
            print(verdict(results,dose))
