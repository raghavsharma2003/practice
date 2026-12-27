"""Rebuild the empty-chat windows and bound comparisons even at missing stops."""
import json,gzip,sys
from pathlib import Path
import numpy as np
from unseeded import trace,spec,ORDERS,PARTS,ARMS,tokenizer,controls,visible
from analyze import bootstrap,write
from broad_stats import masked,shuffle,export,ratings
from topic_counts import counts
from trial_replay import compare

ROOT=Path('outputs/unseeded')
KINDS=('plain','question')
def stem(m,seed,part):return f'{m}.{seed}.{part}.unseeded.'

def read(m,seed,part,t,common,dev=None):
    cfg,rows=spec(m,seed,part)
    if dev:
        src=(Path(dev)/(m+'.unseeded.txt')).open()
    else:src=gzip.open(ROOT/(stem(m,seed,part)+'txt.gz'),'rt')
    with src as f:
        def take():return json.loads(next(f))
        assert take()==dict(spec=cfg,rows=rows)
        def evaluate(h,alt,arm,budget,ids):
            x=take()
            y=x.pop('generated')
            assert x==dict(hop=h+1,alt=alt,arm=arm,budget=budget,ids=ids)
            for a,b in zip(ids,y,strict=True):
                key=tuple(a)
                if key in common:
                    old=common[key]
                    k=min(len(old),len(b))
                    assert old[:k]==b[:k]
                if key not in common or len(b)>len(common[key]):common[key]=b
            return y
        v=trace(t,cfg,rows,evaluate)
        assert take()==dict(complete=True,unique=v['unique']) and not f.read()
    stop=controls(t)
    print(m,seed,part,v['unique'],'prompts')
    out=[]
    for (alt,arm),replies in v['final'].items():
        texts=visible(t,replies)
        for j,row in enumerate(rows):
            prior=[]
            if arm=='rolling':prior=[x[j] for x in v['rolling']]
            if arm=='once':prior=[v['alone'][-1][j]]
            missing=sum(x[-1] not in stop for x in prior)
            end=replies[j][-1] in stop
            q=row['alternate'] if alt else row['bank'][-1]
            text=texts[j]
            out.append(dict(seed=seed,topic=row['index'],alt=alt,arm=arm,
                question=json.dumps([q,text],ensure_ascii=False),plain=text,
                missing=missing,ended=end,known=end and not missing))
    return out

def collect(m):
    t=tokenizer(m,1)
    common={}
    rows=[r for seed in ORDERS for part in PARTS for r in read(m,seed,part,t,common)]
    assert len(rows)==len({(r['seed'],r['topic'],r['alt'],r['arm']) for r in rows})==1440
    return rows

def votes(rows,m,kind,out=None):
    v=masked(dict(all=[r[kind] for r in rows]))
    if out is not None:
        export(v,m,Path(out))
        return
    names=shuffle(v,m)
    d=Path('review/unseeded')/m/kind
    def ballots(prefix):
        if kind=='plain':return ratings(names,d,prefix)
        full=[]
        for j,block in enumerate(np.array_split(np.arange(len(names)),(len(names)+999)//1000)):
            x=''.join((d/(prefix+str(j)+'.txt')).read_text().split())
            assert len(x)==len(block) and set(x)<=set('RN')
            full.extend(x)
        return full
    a,b=ballots(''),ballots('second')
    mapping=dict(zip(names,zip(a,b,strict=True),strict=True))
    yes='H' if kind=='plain' else 'R'
    print(m,kind,len(names),'agreement',np.mean([(x==yes)==(y==yes) for x,y in mapping.values()]))
    for r in rows:r[kind+'_count']=mapping[r[kind]].count(yes)

def stats(array,w):
    assert array.shape==(3,48) and np.issubdtype(array.dtype,np.integer)
    total=array.sum(0)
    draws=w@total
    def rank(p,q):
        pos,t=divmod((len(draws)-1)*p,q)
        a,b=np.partition(draws,[pos,pos+1])[pos:pos+2]
        return (int(a)*(q-t)+int(b)*t)/(q*144)
    return dict(sum=int(total.sum()),mean=total.sum()/144,
        lo=rank(1,40),hi=rank(39,40),adj=rank(1,120),
        **{f's{k}':r.mean() for k,r in zip(ORDERS,array,strict=True)})

def tables(data,w):
    lookup={}
    rates=[]
    for m in 'HR':
        for alt in [False,True]:
            for arm in ARMS:
                subset={(r['seed'],r['topic']):r for r in data[m] if r['alt']==alt and r['arm']==arm}
                assert len(subset)==144
                def get(k):
                    return np.array([[subset[s,t][k] for t in range(48)] for s in ORDERS])
                a,b=get('plain_count'),get('question_count')
                known=get('known')
                assert np.array_equal(known,get('ended')&(get('missing')==0))
                for endpoint,y in [('history',a),('responsive',np.minimum(a,b))]:
                    positive=(y==2)
                    lookup[m,alt,arm,endpoint]=(positive,known,y)
                    rates.append(dict(model=m,alternate=alt,arm=arm,endpoint=endpoint,n=144,
                        incomplete=int((~known).sum()),endpoint_missing=int((~get('ended')).sum()),
                        missing_prior=int((get('missing')>0).sum()),disputed=int((y==1).sum()),
                        rejected=int(((a==2)&(y<2)).sum()),**stats(positive.astype(int),w)))
    tests=[]
    for suffix in ('','64'):
        roll='rolling'+suffix
        once='once'+suffix
        plans=[('H_alone',20,[(1,'H',roll),(-1,'H','alone')]),
               ('H_once',15,[(1,'H',roll),(-1,'H',once)]),
               ('difference',15,[(1,'H',roll),(-1,'H',once),(-1,'R',roll),(1,'R',once)]),
               ('R_alone',None,[(1,'R',roll),(-1,'R','alone')]),
               ('R_once',None,[(1,'R',roll),(-1,'R',once)])]
        forks={'presupposed':[(False,1)],'optional':[(True,1)],
               'presupposed_minus_optional':[(False,1),(True,-1)]}
        for name,goal,terms in plans:
            for endpoint in ('history','responsive'):
                for version in ('observed','adverse','disputes'):
                    for fork,questions in forks.items():
                        result=np.zeros((3,48),int)
                        for sign,m,arm in terms:
                            for alt,factor in questions:
                                z=sign*factor
                                y,known,v=lookup[m,alt,arm,endpoint]
                                if version=='disputes' and z<0:y=(v>0)
                                if version!='observed':y=np.where(known,y,z<0)
                                result+=z*y.astype(int)
                        row=stats(result,w)
                        gate=None
                        if (not suffix and goal and version=='adverse' and
                                fork!='presupposed_minus_optional'):
                            cutoff=goal if fork=='presupposed' else 10
                            gate=bool(row['sum']*100>=cutoff*144 and row['adj']>0 and
                                      min(result.sum(1))>0)
                        tests.append(dict(contrast=name,feedback=suffix or 'full',endpoint=endpoint,
                                          version=version,fork=fork,**row,passed=gate))
    return rates,tests

def report():
    data={}
    for m in 'HR':
        rows=collect(m)
        for kind in KINDS:votes(rows,m,kind)
        data[m]=rows
    scores,tests=tables(data,counts(bootstrap('transfer')))
    write(scores,ROOT/'rates.csv')
    write(tests,ROOT/'comparisons.csv')
    decisions={}
    for e in ('history','responsive'):
        for version in ('presupposed','optional'):
            rows=[x for x in tests if x['endpoint']==e and x['fork']==version and x['passed'] is not None]
            assert len(rows)==3
            for x in rows:print(e,version,x['contrast'],x['mean'],x['adj'],x['passed'])
            decisions[e,version]=all(x['passed'] for x in rows)
    print('primary',decisions['history','presupposed'],'extension',all(decisions['history',f] for f in
          ('presupposed','optional')),'responsive primary',all(decisions[e,'presupposed'] for e in
          ('history','responsive')),'responsive extension',all(decisions.values()))

def replay(m,seed,part):
    name=stem(m,seed,part)
    alt=Path(str(ROOT)+'_replay')
    result=[compare(ROOT/(name+s),alt/(name+s)) for s in ('txt.gz','environment.txt')]
    write(result,alt/(name+'checks.csv'))
    for x in result:print(x['file'],x['bytes_first'],x['exact'])
    assert all(x['exact'] for x in result)

def test():
    w=counts(bootstrap('transfer'))[:1000]
    data={m:[dict(seed=s,topic=t,alt=a,arm=j,plain_count=2*int(m=='H' and j.startswith('rolling')),
                  question_count=2*int(not a),known=True,ended=True,missing=0)
             for s in ORDERS for t in range(48) for a in (False,True) for j in ARMS] for m in 'HR'}
    def check():
        rates,results=tables(data,w)
        assert len(rates)==40 and len(results)==180
        return [x for x in results if x['passed'] is not None]
    first=check()
    assert len(first)==12 and sum(x['passed'] for x in first)==9
    for r in data['R']:
        if r['arm']=='rolling' and not r['alt']:r.update(known=False,missing=1)
    second=check()
    assert sum(x['passed'] for x in second)==7
    assert all(x['sum']==0 for x in second if x['contrast']=='difference' and x['fork']=='presupposed')
    for r in data['H']:
        if r['arm']=='once':r.update(known=False,ended=False)
    assert sum(x['passed'] for x in check())==3
    print('PASS responsive rejection, incomplete endpoints and incomplete earlier chains in interaction')

if __name__=='__main__':
    action,*args=sys.argv[1:]
    if action=='score':report()
    elif action=='test':test()
    elif action=='check':
        m,seed,part,*dev=args
        read(m,int(seed),part,tokenizer(m,1),{},*dev)
    elif action=='replay':
        m,seed,part=args
        replay(m,int(seed),part)
    else:
        assert action=='export'
        m,kind,out=args
        assert kind in KINDS
        votes(collect(m),m,kind,out)
