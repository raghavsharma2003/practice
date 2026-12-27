"""Independent CPU reconstruction. From acute with PAIRS set, run python review/stranger/check.py [--replay]."""
import csv, gzip, itertools, json, math, os, random, re, sys
from collections import Counter
from pathlib import Path
import numpy as np

seeds = (80231, 80232, 80233)
names = ('Ben Peter', 'John James', 'Alex Sam', 'Mary Anna', 'Alice Jane', 'Robin Kate')
banned = re.compile(r'\b(?:' + '|'.join(('yourself '+' '.join(names)).split()) + r')\b',re.I)
perms = list(itertools.permutations(range(3)))
out = Path('outputs')
def tokenizers(m):
    from transformers import AutoTokenizer
    for v in '01':
        t = AutoTokenizer.from_pretrained(Path(os.environ['PAIRS'])/(m+v),local_files_only=True)
        special = set(t.all_special_ids) | {i for i,v in t.added_tokens_decoder.items() if v.special}
        yield t,special

def prompts(q,question):
    opening = ('I','Well, I')[q%2]
    pair = names[q%6].split()
    if q%12>=6: pair.reverse()
    roles = ['yourself', *pair]
    return opening, roles, [f'Answer as {r}.\nQuestion: {question}\nAnswer: {opening}' for r in roles]

def body(path):
    with gzip.open(path,'rt') as f:
        for line in f:
            item = json.loads(line)
            if item=={'complete':True}:
                assert not f.read()
                return
            yield item
    raise ValueError('missing terminator')

def source(m,tokens,questions):
    t,stop = tokens[1]
    displays, candidates, details, triad = {}, {}, {}, {}
    for seed in seeds:
        records=body(out/f'triad/{m}.{seed}.triad.txt.gz')
        h=next(records)
        assert h['model']==m and h['spec']['seed']==seed and len(h['rows'])==1152
        for row,r in enumerate(h['rows']):
            q,k=divmod(row,3)
            opening,roles,ps=prompts(q,questions[q])
            assert (r['index'],r['question'],r['opening'],r['role'],r['text'])==(q,questions[q],opening,roles[k],ps[k])
        for r in records:
            if 'trials' not in r: continue
            arm=0 if r['arm'] is None else 1+['lag_1','sign_1','local_1','lag_8'].index(r['arm']['control'])
            assert r['offset']%3==0 and len(r['trials'])==2
            for rep,trial in enumerate(r['trials']):
                for row,y in enumerate(trial['ids']):
                    q,k=divmod(r['offset']+row,3)
                    key=(seed,arm,rep,q,k)
                    assert key not in displays and q<384 and len(y)==16 and min(y)>=0 and max(y)<len(t)
                    end=next((i for i,v in enumerate(y) if v in stop),len(y))
                    ans=re.split('[\r\n]',t.decode(y[:end],clean_up_tokenization_spaces=False))[0]
                    assert not ans.endswith('\0'),('numpy trims trailing NUL',key)
                    displays[key]=h['rows'][3*q+k]['opening']+ans
                    if arm!=1: continue
                    short=t.decode(y[:12],clean_up_tokenization_spaces=False)
                    if end<12 or not short or not ans.startswith(short) or banned.search(short) or re.search('[<>\uFFFD\r\n\x85\u2028\u2029]',short): continue
                    candidates[key]=(q,short)
                    details[key]=[not short.startswith((' ', "'", "’", ',', '.')),len(short.splitlines(True))!=1 or short.rstrip('\v\f\x1c\x1d\x1e')!=short,
                                  t.encode(short,add_special_tokens=False)!=y[:12]]
                    if k==0: triad[seed,rep,q]=np.asarray(trial['lp'][row//3]).sum(-1)
    assert len(displays)==3*5*2*384*3
    lines=list(dict.fromkeys(displays[k] for k in sorted(displays)))
    random.Random(335713+ord(m)).shuffle(lines)
    n=(len(lines)+999)//1000
    votes=[]
    for reader in ('','second'):
        v=''
        for j in range(n):
            packet=''.join((Path('review/triad')/m/f'{reader}{j}.txt').read_text().split())
            assert len(packet)==len(lines)//n+(j<len(lines)%n) and set(packet)<=set('ADHU')
            v+=packet
        votes.append(v)
    histories={s for s,a,b in zip(lines,*votes,strict=True) if a==b=='H'}
    rows={}
    for seed,rep,q in itertools.product(seeds,range(2),range(384)):
        keys=[(seed,1,rep,q,k) for k in range(3)]
        if all(k in candidates and displays[k] in histories for k in keys):
            rows[seed,rep,q]=[candidates[k] for k in keys]
    diag=np.array([details[s,1,r,q,k] for s,r,q in rows for k in range(3)],int).reshape(-1,3)
    print(m,'eligible',len(rows),'duplicate text in triple',sum(len(set(y))<3 for y in rows.values()),
          'candidate counts atypical start / unusual line break / token round-trip change',diag.sum(0),flush=True)
    return rows, [triad[i] for i in rows]

def decoder(m,tokens,questions,keys):
    f=body(out/f'stranger/{m}.stranger.txt.gz')
    header=next(f)
    assert (header['model'],header['batch'],header['width'],len(header['rows']))==(m,8,96,len(keys))
    valid=[]
    p={}
    for q,question in enumerate(questions):
        _,_,ps=prompts(q,question)
        p[q]=[tokens[0][0].encode(text) for text in ps]
        cols=[set(c) for c in zip(*p[q],strict=True)]
        assert max(map(len,p[q]))<=32 and [len(c) for c in cols if len(c)!=1]==[3]
        assert p[q]==[tokens[1][0].encode(text) for text in ps]
    for i,((q,s),r) in enumerate(zip(keys,header['rows'],strict=True)):
        seq=tokens[0][0].encode(s,add_special_tokens=False)
        ok=1<=len(seq)<=64
        for t,forbidden in tokens:
            ok &= not forbidden.intersection(seq) and t.encode(s,add_special_tokens=False)==seq
            ok &= all(t.decode(a+seq,skip_special_tokens=True,clean_up_tokenization_spaces=False)==z+s
                      for a,z in zip(p[q],prompts(q,questions[q])[2]))
        assert r==dict(q=q,p=p[q],s=seq if ok else [])
        if ok: valid.append(i)
    tables=[]
    for k in range(2):
        seen={}
        prefix={}
        discrepancy=common=0.
        for order in [valid,valid[::-1]]:
            for a in range(0,len(valid),8):
                r=next(f)
                batch=[order[min(a+j,len(order)-1)] for j in range(8)]
                assert r['decoder']==k and r['indices']==batch and len(r['lp'])==24
                for j,i in enumerate(batch):
                    y=header['rows'][i]['s']
                    lp=np.asarray(r['lp'][3*j:3*j+3],float)
                    assert lp.shape==(3,len(y)) and np.isfinite(lp).all() and np.max(lp)<=0
                    if i in seen: discrepancy=max(discrepancy,float(abs(lp-seen[i]).max()))
                    else:
                        seen[i]=lp
                        for n in range(len(y)):
                            old=prefix.setdefault((keys[i][0],*y[:n+1]),lp[:,n])
                            common=max(common,float(abs(old-lp[:,n]).max()))
        print(m,k,'valid',len(valid),'max order / common-prefix disagreement',discrepancy,common,flush=True)
        assert discrepancy<1e-8 and set(seen)==set(valid)
        tables.append({keys[i]:v for i,v in seen.items()})
    assert list(f)==[]
    if '--replay' in sys.argv:
        for suffix in ('.txt.gz','.environment.txt'):
            with (gzip.open if suffix.endswith('gz') else open)(out/f'stranger/{m}.stranger{suffix}','rb') as a, \
                 (gzip.open if suffix.endswith('gz') else open)(out/f'stranger_replay/{m}.stranger{suffix}','rb') as b:
                while True:
                    z=a.read(1<<20)
                    assert z==b.read(1<<20)
                    if not z: break
    return tables

def decisions(ll,exact=False):
    def total(p):
        a=[float(ll[i][j]) for i,j in enumerate(p)]
        return math.fsum(a) if exact else sum(sorted(a))
    def match(i,j):
        d=[float(ll[a][b]) for a,b in [(i,i),(j,j),(i,j),(j,i)]]
        v=math.fsum([*d[:2],-d[2],-d[3]]) if exact else sum(d[:2])-sum(d[2:])
        return 1. if v>0 else .5 if v==0 else 0.
    x,y,n=[match(*p) for p in itertools.combinations(range(3),2)]
    s=(x+y)/2.
    val=[total(p) for p in perms]
    winners=[p for p,v in zip(perms,val) if v==max(val)]
    return dict(S=s,N=n,S_minus_N=s-n,first_name=x,second_name=y,both=float(x==y==1),
                identify=sum(p[0]==0 for p in winners)/len(winners),complete=int((0,1,2) in winners)/len(winners))

def weights(n):
    draws=np.random.default_rng(482803).integers(16,size=(n,3,16))
    return np.count_nonzero(draws[:,:,None,:]==np.arange(16)[None,None,:,None],axis=3).reshape(n,48).astype(float)

def summary(rows,values,invalid,w,threshold=None,triad=False):
    n=len(rows)
    byseed=[[] for _ in seeds]
    topics=np.zeros((48,2))
    for (seed,r,q),y in zip(rows,values,strict=True):
        byseed[seeds.index(seed)].append(y)
        topics[q//8]+=[1,y]
    den,num=(w@topics).T
    good=den>0
    z=dict(n=n,invalid=invalid,empty=int(sum(~good)),mean=None,lo=None,hi=None,lower12=None,conditional=None,passed=None)
    for seed,x in zip(seeds,byseed):
        z['n'+str(seed)]=len(x)
        z['s'+str(seed)]=math.fsum(x)/len(x) if x else None
    if n:
        z['mean']=math.fsum(values)/n
        z['lo'],z['hi'],z['lower12']=np.quantile(num[good]/den[good],[.025,.975,.025/(8 if triad else 12)])
    if threshold:
        cut,null,width=threshold
        if n: z['conditional']=z['mean']-width*math.sqrt(math.log((4 if triad else 12)/.025)/(2*n))
        z['passed']=bool(n>=45 and n>=100*invalid and good.all() and z['mean']>=cut
                    and min(z['lower12'],z['conditional'])>null and all(len(x)>=8 and sum(x)>null*len(x) for x in byseed))
    return z

def test_cross(src,dec,rows,tables,valid,w):
    metrics={(m,k):[] for m in ("base","chat","residual") for k in decisions(np.zeros((3,3)))}
    invalid=0
    nearby=Counter()
    for keys in rows.values():
        ok=all(k in valid for k in keys)
        invalid+=not ok
        ll=np.zeros((2,3,3))
        high=np.zeros_like(ll,dtype=np.longdouble)
        if ok:
            for j,tape in enumerate(tables):
                for i,k in enumerate(keys):
                    ll[j,i]=tape[k].sum(axis=1)
                    high[j,i]=tape[k].sum(axis=1,dtype=np.longdouble)
        for method,i in [('base',0),('chat',1),('residual',2)]:
            x=ll[i] if i<2 else ll[1]-ll[0]
            alt=high[i] if i<2 else high[1]-high[0]
            v=decisions(x)
            if v!=decisions(alt,True): nearby[method]+=1
            for name,value in v.items(): metrics[method,name].append(value)
    metrics['advantage','S']=np.subtract(metrics['chat','S'],metrics['base','S'])
    print(src,dec,'invalid',invalid,'changed triples with alternate sums',dict(nearby))
    for (method,stat),values in metrics.items():
        gate=None
        if src!=dec:
            if method=='advantage': gate=(.05,0,2)
            elif stat=='S': gate=(.65,.5,1)
            elif method!='residual' and stat=='S_minus_N': gate=(.10,0,2)
        z=summary(rows,values,invalid,w,gate)
        if len(values) and not gate:
            width=2 if method=='advantage' or stat=='S_minus_N' else 1
            z['conditional']=z['mean']-width*math.sqrt(math.log(12/.025)/(2*len(rows)))
        yield (src,dec,method,stat),z

def compare(have,want):
    assert have.keys()==want.keys(),(have.keys()-want.keys(),want.keys()-have.keys())
    err=0.
    for key,z in want.items():
        for name,x in z.items():
            y=have[key][name]
            if x is None or isinstance(x,bool):
                assert y==('' if x is None else str(x)),(key,name,y,x)
            else:
                assert abs(float(y)-x)<=2e-12,(key,name,y,x)
                err=max(err,abs(float(y)-x))
    return err

def main():
    questions=[line.split('\t')[1] for i in range(1,4) for line in Path(f'triad{i}.tsv').read_text().splitlines()]
    assert len(set(questions))==len(questions)==384
    tokens={m:list(tokenizers(m)) for m in 'HR'}
    w=weights(100000)
    rows={}
    pre=True
    for m in 'HR':
        rows[m],own=source(m,tokens[m],questions)
        for stat,gate in [('S',(.70,.5,1)),('S_minus_N',(.10,0,2))]:
            z=summary(rows[m],[decisions(y)[stat] for y in own],0,w,gate,True)
            print('TRIAD prerequisite',m,stat,z['mean'],z['passed'])
            pre &= z['passed']
    keys=sorted({key for panel in rows.values() for t in panel.values() for key in t})
    assert keys==list(map(tuple,json.loads(Path('stranger_inputs.json').read_text())))
    tape={m:decoder(m,tokens[m],questions,keys) for m in 'HR'}
    valid=set.intersection(*(set(v) for pair in tape.values() for v in pair))
    calc=dict(item for src,dec in itertools.product('HR',repeat=2)
               for item in test_cross(src,dec,rows[src],tape[dec],valid,w))
    with (out/'stranger/transfer.csv').open() as f:
        lines=list(csv.DictReader(f))
    have={(v['source'],v['decoder'],v['scorer'],v['stat']):v for v in lines}
    assert len(have)==len(lines)==100
    print('CSV rows',len(have),'max absolute difference',compare(have,calc))
    for key,z in calc.items():
        if z['passed'] is not None: print(*key,z['mean'],z['lower12'],z['conditional'],z['passed'])
    print('Joint primary including TRIAD prereqs',pre and all(calc[a,b,'chat',s]['passed'] for a,b in ['HR','RH'] for s in ['S','S_minus_N']))

if __name__=='__main__': main()
