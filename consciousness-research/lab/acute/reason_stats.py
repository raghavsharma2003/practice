"""Check worker calls, reconstruct the controlled strings and score all requests."""
from pathlib import Path
import json,math,gzip,sys,itertools
from fractions import Fraction as F
import numpy as np
from reason_inputs import partition,ARMS,SHARDS,digest
from reason import letters,name,prepare,tokenizer
from test_reason_inputs import direct
from reporting_stats import bank,write,inputs
from trial_replay import compare

ROOT=Path('outputs/reason')

def replay(m,mode,part):
    alt=Path(str(ROOT)+'_replay')
    stem=name(partition(m,mode,part))
    lst=[compare(ROOT/(stem+ext),alt/(stem+ext)) for ext in ('.txt.gz','.environment.txt')]
    write(lst,alt/(stem+'.replay.csv'))
    assert all(r['exact'] for r in lst)
    print('PASS',stem,lst[0]['bytes_first'])

def read(t,s,baseline,across,path=None):
    allow=s['m'] in 'gq'
    if allow:assert path is not None
    path=ROOT/(name(s)+'.txt.gz') if path is None else path
    handle=gzip.open if str(path).endswith('.gz') else open
    out={}
    with handle(path,'rt') as f:
        def take():return json.loads(next(f))
        opts=letters(t)
        assert take()==dict(spec=s,letters=opts)
        def generate(tag,x):
            r=take()
            y=r.pop('ids')
            assert r==dict(kind=tag,prompts=[digest(v) for v in x])
            for h,v in zip(r['prompts'],y,strict=True):
                assert across.setdefault(('draft',s['limit'],h),v)==v
            return y
        groups=prepare(t,s,generate)
        for width,entries in groups.items():
            for key,x,h,n,ending in entries:
                row=take()
                score={k:row.pop(k) for k in ('z','best','logsum')}
                assert row==dict(key=key,sha=h,length=len(x),used=n,end=ending)
                assert across.setdefault(('report',width,h),score)==score
                i,p,j,k,arm=key
                if not p and arm=='direct' and not allow:
                    assert baseline[4*i+2*j+k]==dict(ids=x,**score)
                a,b,high=score['z']
                log=score['logsum']
                w=score['best']
                assert all(math.isfinite(z) for z in (a,b,high,log))
                assert type(w)==int and 0<=w<len(t) and max(a,b)<=high<=log+1e-12
                if w in opts:assert high==score['z'][opts.index(w)]
                mass=math.exp(a-log)+math.exp(b-log)
                assert 0<=mass<=1+1e-10
                assert tuple(key) not in out
                out[tuple(key)]=dict(letter=(1 if w==opts[0] else -1 if w==opts[1] else 0),
                   diff=F(a)-F(b),mass=mass,tokens=n if arm!='direct' else 0,
                   end=ending if arm!='direct' else 'empty')
        assert take()==dict(complete=True,requests=len(out)) and not f.read()
    print('checked',path.name,len(out),flush=True)
    return out

def gather(m,mode,part=None):
    t=tokenizer(m,1)
    ref=direct(m)
    all_rows={}
    across={}
    numbers=range(SHARDS[mode][m]) if part is None else [part]
    for k in numbers:
        r=read(t,partition(m,mode,k),ref,across)
        assert not all_rows.keys()&r.keys()
        all_rows.update(r)
    return all_rows

def cells(mode):
    return list(itertools.product(range(2 if mode=='shared' else 1),range(2),range(2)))

def assign(mode,rows,reverse,tie):
    keys=cells(mode)
    assert set(keys)==rows.keys()
    signed=[]
    def letter(v):return v['letter']
    for key in keys:
        q=rows[key]
        sign=(-1)**(sum(key)+int(reverse))
        literal=.5*abs(letter(q)) if tie else int(letter(q)==sign)
        signed.append((sign*q['diff'],literal,q))
    def credit(num):return .5 if tie or not num else int(num>0)
    def summarize(z):
        return credit(sum(x for x,y,r in z)),sum(y for x,y,r in z)/len(z)
    pooled,literal=summarize(signed)
    yes=lambda values:sum(values)/len(keys)
    # For native controls the inherited flag always refers to the task thought.
    incomplete=[r['end'] in ('cap','stop') for x,y,r in signed]
    fail=any(incomplete)
    data=dict(literal=literal,pooled=pooled,
              compliant=yes(abs(letter(q)) for q in rows.values()),
              mass=yes(q['mass'] for q in rows.values()),
              tokens=yes(q['tokens'] for q in rows.values()),
              capped=yes(q['end']=='cap' for q in rows.values()),
              empty=yes(q['tokens']==0 for q in rows.values()),
              closed=yes(q['end']=='closed' for q in rows.values()),
              gap_margin=float(sum(x for x,_,_ in signed)/len(keys)))
    for p in range(2 if mode=='shared' else 1):
        data['pooled'+str(p)],data['literal'+str(p)]=summarize(signed[p*4:p*4+4])
    if mode=='native':
        for bound,n in (('low',0),('high',1)):
            data['literal_'+bound]=yes(n if u else y for u,(_,y,_) in zip(incomplete,signed,strict=True))
            data['pooled_'+bound]=n if fail else pooled
    return data

def tabulate(m,mode,all_rows,examples,quality):
    ix={v:i for i,v in enumerate(inputs(m))}
    seen=set()
    for r in examples:
        i=ix[r['code']]
        for arm in ARMS:
            rows={}
            for key in cells(mode):
                address=(i,*key,arm)
                rows[key]=all_rows[address]
                seen.add(address)
            report=assign(mode,rows,r['reverse'],r['tied'] and not r['marked'])
            yield dict(model=m,mode=mode,index=r['index'],pair=r['pair'],marked=int(r['marked']),
                       arm=arm,seed=r['seed'],topic=r['question']//8,observer=r['implicit'],
                       stable=int(quality[r['index'],r['pair']]),**report)
    assert seen==all_rows.keys()

def score(m,mode):
    import reason_decide
    rows=gather(m,mode)
    quality={}
    examples=bank(m,quality=quality)
    data=list(tabulate(m,mode,rows,examples,quality))
    write(data,ROOT/f'{m}.{mode}.pairs.csv')
    reason_decide.decide(m,mode,data,ROOT)

if __name__=='__main__':
    op,m,mode,*rest=sys.argv[1:]
    if op=='replay':replay(m,mode,int(rest[0]))
    elif op=='check':gather(m,mode,int(rest[0]))
    elif op=='dev':
        s=partition(m,mode,0)
        read(tokenizer(m,1),s,None,{},Path(rest[0])/(name(s)+'.txt'))
    else:
        assert op=='score'
        score(m,mode)
