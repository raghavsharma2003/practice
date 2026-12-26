"""Independently replay the neutral screen and the original full stopping rule."""
import sys,json,gzip
from pathlib import Path
import numpy as np
from analyze import write
from capacity_stats import thresholds,valid,summary,decide
from protect import orders,config,tokenizer
from reuse import make

def read(path,m):
    tiny=m=='q'
    t=tokenizer(m,1)
    with (path.open() if tiny else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        items=make(t,'cpu')[2]
        assert h['items']==items and h['model']==m
        first=h['clean']
        ref=thresholds(items,first)
        selected={}
        screen=[]
        audit=[]
        for i in range(1 if tiny else len(list(orders()))):
            spec=config(i)
            accepted={str(d) for d in spec['doses']}
            ids=[{'raw':first}]
            for v in spec['levels'][:1 if tiny else 3]:
                r=take()
                assert r['i']==i and r['arm']==spec['rule']+[v]
                assert set(r['result'])=={'raw','0.08','0.15'}
                ids.append(r['result'])
                for label,z in r['result'].items():
                    rates=thresholds(items,z)
                    ok=valid(rates,ref)
                    if not ok:
                        if label=='raw':accepted.clear()
                        else:accepted.discard(label)
                    screen.append(dict(index=i,rule=' '.join(spec['rule']),level=v,scale=label,passed=ok,
                        read=rates[0],add=rates[1],subtract=rates[2],recipient=rates[3],donor=rates[4]))
                for dose in spec['doses']:
                    k=str(dose)
                    one=t.encode(items[0]['text']+'1')[-1]
                    for u,(note,shift) in enumerate(zip(r['details'],[0,0,1,2,3],strict=True)):
                        g=np.array(note['clean'])
                        delta=np.array(note['raw'])-g
                        alpha=np.array(note[k]['alpha'])
                        assert np.all(alpha>0) and np.all(np.isfinite(alpha))
                        assert np.all(np.array(note['kl'])>=-1e-9)
                        gap=np.array(note[k]['gap'])
                        np.testing.assert_allclose(gap,g+alpha*delta,atol=1e-8,rtol=2e-7)
                        for j,row in enumerate(items[:16]):
                            raw=r['result']['raw'][u][j]
                            top=r['result'][k][u][j]
                            target=row['targets'][shift]
                            if top==target:assert gap[j]>=-1e-8
                            if top==one:assert gap[j]<=1e-8
                            audit.append(dict(index=i,level=v,scale=k,assignment=u,case=j,
                                clean=int(first[u][j]==target),raw=int(raw==target),scaled=int(top==target),
                                one=int(top==one),gap=g[j],raw_gap=note['raw'][j],scaled_gap=gap[j],
                                alpha=alpha[j],raw_kl=note['kl'][j]))
            if i==0 and not tiny:
                assert not accepted
                with gzip.open('outputs/persistence/R.tail6.txt.gz','rt') as old:
                    assert json.loads(next(old))['spec']==spec
                    next(old)
                    for record in ids:assert json.loads(next(old))['winners']==record
            if accepted:selected[i]=ids
        assert take()==dict(complete=True,selected=list(selected)) and not f.read()
    return selected,screen,audit

def choose(options):
    if not options:return None
    return next((i for i in sorted(options) if options[i][0]>=.34),
                min(options,key=lambda i:(-options[i][0],i)))

def confirm(root,selected):
    rows=[]
    ceilings={}
    for i,ids in selected.items():
        path=root/('R.safe'+str(i)+'.txt.gz')
        spec,checks,table,status=summary(path,'R',expected=config(i))
        with gzip.open(path,'rt') as f:
            for _ in range(2):next(f)
            for record in ids:assert json.loads(next(f))['winners']==record
        for v in table:rows.append(dict(index=i,rule=' '.join(spec['rule']),**v))
        ceiling=decide(spec,status)
        if ceiling:
            assert i>0
            ceilings[i]=ceiling
    if rows:write(rows,root/'R.confirm.csv')
    i=choose(ceilings)
    print('ceilings',ceilings)
    if i is None:print('no candidate')
    else:print('candidate',i,config(i)['rule']+[ceilings[i][0]],ceilings[i][1])

def test():
    assert choose({}) is None
    assert choose({3:(.38,.15),1:(.34,.08),2:(.46,.15)})==1
    assert choose({5:(.30,.15),1:(.22,.15),3:(.30,.08)})==3
    print('PASS candidate order')

if __name__=='__main__':
    test()
    if len(sys.argv)>1 and sys.argv[1]=='q':
        sel,screen,audit=read(Path(sys.argv[2])/'q.protect.txt','q')
        print(len(screen),len(audit))
    elif len(sys.argv)>1 and sys.argv[1]=='R':
        root=Path('outputs/protect')
        sel,screen,audit=read(root/'R.protect.txt.gz','R')
        v=[z for z in audit if z['index']==0 and z['scale']=='0.08' and z['level']==.10
                          and z['clean'] and z['raw'] and not z['scaled']]
        print('screened in',list(sel))
        print('new misses',len(v),'one',sum(z['one'] for z in v))
        if v:
            for q in ['alpha','raw_kl']:
                a=[z[q] for z in v]
                print(q,min(a),np.median(a),max(a))
        write(screen,root/'R.screen.csv')
        write(audit,root/'R.extrapolation.csv')
        confirm(root,sel)
