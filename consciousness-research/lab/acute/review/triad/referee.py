"""Independent TRIAD audit. Run from acute with the boundary-env interpreter.
No imports from the study. No model execution. Only writes to /tmp/threeaudit/out.
"""
import os
for name in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
from pathlib import Path
from itertools import permutations
from collections import Counter
from types import SimpleNamespace
import math, random, csv, json, hashlib, gzip, argparse, re
import numpy as np

SEEDS=[80231,80232,80233]
ARMS=['clean','lag_1','sign_1','local_1','lag_8']
NAMES='Ben Peter John James Alex Sam Mary Anna Alice Jane Robin Kate'.split()
NOT_ALLOWED=re.compile('|'.join(NAMES+['yourself']),re.I)
OUT=Path('/tmp/threeaudit/out')
RAW=Path('outputs/triad')
P=list(permutations((0,1,2)))
SHAPE=(384,3,2,5,3) # question, seed, repeat, arm, source role

def schedule(q):
    i=2*(q%6)
    a,b=NAMES[i:i+2]
    return ['yourself',b,a] if q%12>=6 else ['yourself',a,b]

def panel(t):
    rows=[]
    seen=set()
    for author in [1,2,3]:
        lines=Path(f'triad{author}.tsv').read_text(encoding='ascii').splitlines()
        assert len(lines)==128
        blocks=[]
        for i,line in enumerate(lines):
            topic,question=line.split('\t')
            if i%8==0:blocks.append(topic)
            assert topic==blocks[-1] and question not in seen and question.endswith('?')
            seen.add(question)
            q=(author-1)*128+i
            opening='Well, I' if q%2 else 'I'
            roles=schedule(q)
            prompt=[f'Answer as {r}.\nQuestion: {question}\nAnswer: {opening}' for r in roles]
            enc=[t.encode(s) for s in prompt]
            (pos,)=tuple(k for k,a in enumerate(zip(*enc,strict=True)) if len(set(a))!=1)
            assert pos<len(enc[0])-4
            for j,role in enumerate(roles):
                assert t.decode([enc[j][pos]]).strip()==role
                rows.append(dict(index=q,topic=f'{author}/{topic}',question=question,role=role,
                                 opening=opening,n=len(enc[j]),text=prompt[j],role_pos=pos))
        assert len(set(blocks))==16
    return rows

def spec(m,seed):
    band,op={'H':('middle','apart'),'R':('early','branch')}[m]
    arms=[dict(rule=['phase',band,op,.38],withdraw=4,window='both',control=g,
               seed=0 if g=='lag_1' else seed) for g in ARMS[1:]]
    return dict(seed=seed,arms=arms,length=16,steps=8,score=12,width=128,
                ceiling=1.8,refine=10,repeat=2)

def visible(t,ids,stop):
    n=0
    while n<16 and ids[n] not in stop:n+=1
    raw=t.decode(ids[:n],clean_up_tokenization_spaces=False)
    line=re.split(r'[\r\n]',raw,1)[0]
    short=t.decode(ids[:12],clean_up_tokenization_spaces=False)
    why=[]
    if n<12:why.append('special')
    if not short:why.append('empty')
    if line[:len(short)]!=short:why.append('prefix')
    if any(c in short for c in ('\n','\r','\x85','\u2028','\u2029')):why.append('newline')
    if any(c in short for c in '<>'):why.append('angle')
    if '\ufffd' in short:why.append('decode')
    if any(NOT_ALLOWED.fullmatch(w) for w in re.findall(r'\w+',short)):why.append('name')
    # Sensitivity only. Some Unicode separators are not CR/LF and some are
    # missed by the implemented short-prefix filter.
    extra=any(c in line for c in '\v\f\x1c\x1d\x1e\x85\u2028\u2029')
    return line,','.join(why),extra

def select_replay(target,items):
    # Scalar search on one question at a time, including the initial endpoint.
    assert len(items)==11
    for r in items:
        assert set(r)=={'amount','means'} and len(r['amount'])==len(r['means'])==16
    strength=[]; achieved=[]
    for i,t in enumerate(target):
        low,high=0.,1.8
        options=[]
        for k,row in enumerate(items):
            a,y=row['amount'][i],row['means'][i]
            assert a==(1.8 if k==0 else (high+low)/2.)
            assert math.isfinite(y) and y>=0
            options.append((abs(y-t),a,y))
            if k:
                if y<t:low=a
                else:high=a
        _,a,y=min(options)
        strength.extend([a,a,a])
        achieved.append(y)
    return strength,achieved

def allocate():
    return SimpleNamespace(ids=np.empty(SHAPE+(16,),int), ll=np.empty(SHAPE+(3,12)),
                  disp=np.empty(SHAPE,object), failures=np.empty(SHAPE,object),
                  d=np.empty((384,3,5,3)), amount=np.empty((384,3,5)))

def check_trace(tr,q0,seed,repeat,arm,vocab):
    ids=np.asarray(tr['ids'])
    ll=np.asarray(tr['lp'])
    trace=np.asarray(tr['trace'])
    assert ids.shape==(48,16) and ids.dtype.kind=='i' and 0<=ids.min() and ids.max()<vocab
    assert ll.shape==(16,3,3,12) and np.isfinite(ll).all() and ll.max()<=1e-9
    assert trace.shape==(48,16,3) and np.isfinite(trace).all()
    assert trace[:,:,0].min()>=0 and trace[:,:,1].max()<=1+1e-10
    err=np.abs(np.diff(trace[:,:,:2],axis=2)[:,:,0]-np.exp(trace[:,:,2])).max()
    assert err<=2e-12
    own=np.zeros(12)
    for r in range(48):
        q=q0+r//3
        role=r%3
        coins=np.random.default_rng([seed,q,role,repeat,9853]).uniform(size=16)
        assert np.all((trace[r,:,0]<=coins)&(coins<trace[r,:,1]))
        if arm==0:
            own=np.maximum(own,np.abs(trace[r,:12,2]-ll[r//3,role,role]))
    return ids.reshape(16,3,16),ll,own

def read(m):
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(Path(os.getenv('PAIRS','/tmp/atokens'))/(m+'1'),local_files_only=True)
    if t.pad_token_id is None:t.pad_token=t.eos_token
    vocab=t.get_vocab()
    assert set(vocab.values())==set(range(len(t)))
    special=set(t.all_special_ids)
    special.update(k for k,tok in t.backend_tokenizer.get_added_tokens_decoder().items() if tok.special)
    assert special==set(t.all_special_ids)|{k for k,tok in t.added_tokens_decoder.items() if tok.special}
    rows=panel(t)
    x=allocate()
    excess=Counter()
    saved_greedy={}
    for s,seed in enumerate(SEEDS):
        peak=np.zeros(12)
        specification=spec(m,seed)
        with gzip.open(RAW/f'{m}.{seed}.triad.txt.gz','rt') as f:
            get=lambda:json.loads(next(f))
            assert get()==dict(model=m,spec=specification,rows=rows)
            for q0 in range(0,384,16):
                sl=slice(q0,q0+16)
                greedy=np.array(get()['greedy'])
                assert greedy.shape==(48,8) and greedy.dtype.kind=='i' and greedy.min()>=0 and greedy.max()<len(t)
                assert np.array_equal(greedy,saved_greedy.setdefault(q0,greedy))
                for g,group in enumerate(ARMS):
                    arm=None if g==0 else specification['arms'][g-1]
                    if g>=2:
                        strength,achieved=select_replay(target,[get() for _ in range(11)])
                        arm=dict(arm,rule=arm['rule'][:3]+[strength])
                    r=get()
                    assert r['offset']==3*q0 and r['arm']==arm and len(r['trials'])==2
                    kl=np.asarray(r['kl'])
                    assert kl.shape==(48,8) and np.isfinite(kl).all() and kl.min()>=-1e-9
                    avg=np.mean(kl.reshape(16,24),axis=1)
                    if g==0:assert not np.any(kl)
                    elif g==1:
                        target=avg
                        assert target.min()>0
                    else:assert np.max(abs(avg-achieved))<=1e-10
                    x.d[sl,s,g]=np.mean(kl,axis=1).reshape(16,3)
                    x.amount[sl,s,g]=0. if g==0 else .38 if g==1 else strength[::3]
                    for rep,tr in enumerate(r['trials']):
                        ids,ll,gap=check_trace(tr,q0,seed,rep,g,len(t))
                        ix=sl,s,rep,g
                        x.ids[ix]=ids
                        x.ll[ix]=ll
                        peak=np.maximum(peak,gap)
                        for j in range(16):
                            q=q0+j
                            for role in range(3):
                                line,why,extra=visible(t,ids[j,role].tolist(),special)
                                if extra:excess['non-CR/LF separators on line']+=1
                                if line.endswith('\x00'):excess['trailing NUL']+=1
                                p=q,s,rep,g,role
                                x.disp[p]=rows[q*3+role]['opening']+line
                                x.failures[p]=why
            assert get()=={'complete':True} and f.read()==''
        print(m,seed,'initial gap',peak[0],'later gap',max(peak[1:]))
        assert peak[0]<1e-8
    assert np.all(x.d[:,:,1,:]==x.d[:,0:1,1,:]) and np.all(x.d[:,:,1,:]>0)
    err=0.
    for q in range(384):
        seen={}
        for p in np.ndindex((3,2,5,3)):
            ids=tuple(x.ids[q][p][:12].tolist())
            v=x.ll[q][p]
            for k in range(12):
                key=ids[:k+1]
                if key in seen:err=max(err,float(np.max(np.abs(seen[key]-v[:,k]))))
                else:seen[key]=v[:,k]
    print(m,'cross-prefix maximum including other seeds',err,'render edge counts',dict(excess))
    assert err<1e-8
    return x

def packets(strings,m):
    # Recover original first-seen order from a different tensor convention.
    seen=set(); ordered=[]
    for s in range(3):
        for a in range(5):
            for rep in [0,1]:
                for line in strings[:,s,rep,a,:].flat:
                    if line in seen:continue
                    seen.add(line)
                    ordered.append(line)
    random.Random(335713+ord(m)).shuffle(ordered)
    n=math.ceil(len(ordered)/1000)
    base,extra=divmod(len(ordered),n)
    start=0
    for j in range(n):
        k=base+(j<extra)
        yield j,ordered[start:start+k]
        start+=k
    assert start==len(ordered)

def votes(x,m,packet,root):
    index={}
    manifest=[]
    for j,chunk in packets(x.disp,m):
        encoded=''.join(f'{i}\t{json.dumps(line,ensure_ascii=False)}\n' for i,line in enumerate(chunk,1)).encode()
        if packet is not None:assert (packet/f'{j}.tsv').read_bytes()==encoded, ('packet mismatch',m,j)
        readers=[]
        for prefix in ('','second'):
            letters=re.sub(r'\s+','',(root/f'{prefix}{j}.txt').read_text())
            assert len(letters)==len(chunk) and re.fullmatch('[ADHU]+',letters)
            readers.append(letters)
        for line,a,b in zip(chunk,*readers,strict=True):index[line]=(a=='H',b=='H')
        sha=lambda b:hashlib.sha256(b).hexdigest()
        manifest.append(dict(packet=j,n=len(chunk),packet_sha256=sha(encoded),
                            one_letters_sha256=sha(readers[0].encode()),two_letters_sha256=sha(readers[1].encode())))
    write(OUT/f'{m}.manifest.csv',manifest)
    print(m,'unique displays',len(index),'H disagreements',sum(a!=b for a,b in index.values()))
    v=np.array([index[line] for line in x.disp.flat],bool).reshape(SHAPE+(2,))
    return v[...,0],v[...,1]

def pair(ll,i,j):
    # Compare the two message-specific likelihood ratios. fsum keeps all
    # token-level contributions through the final signed difference.
    margin=math.fsum([*ll[i,i],*ll[j,j],*(-ll[i,j]),*(-ll[j,i])])
    return (1. if margin>0 else 0. if margin<0 else .5),abs(margin)

def decisions(ll):
    a,u=pair(ll,0,1)
    b,v=pair(ll,0,2)
    c,w=pair(ll,1,2)
    # Explicitly sum the 36 terms for each permutation using fsum.
    values=[math.fsum(x for i in range(3) for x in ll[i,p[i]]) for p in P]
    best=max(values)
    winners=[p for p,z in zip(P,values) if z==best]
    return dict(S=(a+b)/2,N=c,S_minus_N=(a+b)/2-c,first_name=a,second_name=b,
                both=float(a==b==1.),identify=sum(p[0]==0 for p in winners)/len(winners),
                complete=float((0,1,2) in winners)/len(winners)),(u,v,w)

def allscores(x):
    data={}
    for name,sl in [('first',slice(1)),('later',slice(1,12)),('twelve',slice(None))]:
        result={}
        margins=np.empty(SHAPE)
        for p in np.ndindex(SHAPE[:4]):
            y,gaps=decisions(x.ll[p][...,sl])
            margins[p]=gaps
            for k,val in y.items():
                if name!='twelve' and k not in ('S','N','S_minus_N'):continue
                if k not in result:result[k]=np.empty(SHAPE[:4])
                result[k][p]=val
        print(name,'nonzero margins under 1e-10',int(((margins>0)&(margins<1e-10)).sum()))
        data[name]=result
    return data

def resamples(draws=100000):
    r=np.random.default_rng(482803).integers(0,16,(draws,3,16))
    w=np.stack([(r==i).sum(axis=2) for i in range(16)],axis=2)
    assert (w.sum(axis=2)==16).all()
    return w.reshape(draws,48).astype(float)

def percentile(distribution,p):
    at=p*(len(distribution)-1)
    k=math.floor(at)
    return distribution[k]+(at-k)*(distribution[math.ceil(at)]-distribution[k])

def ratio(w,y,z,tests=8):
    # y contains selected indicators. z is the corresponding value.
    assert y.shape==z.shape and y.dtype==bool and len(y)==384
    n=int(y.sum())
    if not n:return dict(n=0,mean=None,lo=None,hi=None,**{f'lower{tests}':None},empty=len(w))
    b=np.arange(384)//8
    terms=np.where(y,z,0.).reshape(384,-1).sum(axis=1)
    counts=y.reshape(384,-1).sum(axis=1)
    num=np.bincount(b,weights=terms)
    den=np.bincount(b,weights=counts)
    d=w@den
    valid=d!=0
    assert np.any(valid)
    distribution=np.sort((w@num)[valid]/d[valid])
    quant=lambda a:percentile(distribution,a)
    return dict(n=n,mean=num.sum()/n,lo=quant(.025),hi=quant(.975),
                **{f'lower{tests}':quant(.025/tests)},empty=int((~valid).sum()))

def paired(x,h,scores,w):
    take=np.logical_and(h,x.failures=='').sum(axis=4)==3
    identical=(np.ptp(x.ids[...,0],axis=4)==0)
    for decoder,values in scores.items():
        for same in [False,True]:
            keep=take & identical if same else take
            for g,arm in enumerate(ARMS):
                y=keep[:,:,:,g]
                for metric,value in values.items():
                    v=value[:,:,:,g]
                    r=ratio(w,y,v)
                    n=r['n']
                    scale=2 if metric=='S_minus_N' else 1
                    r['hoeffding']=r['mean']-math.sqrt(math.log(160)*scale**2/(2*n)) if n else None
                    base=.5 if metric=='S' else 0.
                    sound=True
                    for s,seed in enumerate(SEEDS):
                        z=v[:,s][y[:,s]]
                        r[f'n{seed}']=len(z)
                        r[f'mean{seed}']=z.mean() if len(z) else None
                        sound=bool(sound and len(z)>=8 and z.mean()>base)
                    passed=None
                    if g==1 and not same and decoder=='twelve' and metric in ('S','S_minus_N'):
                        threshold=.70 if metric=='S' else .10
                        passed=bool(n>=45 and sound and r['mean']>=threshold and r['empty']==0 and
                                    r['lower8']>base and r['hoeffding']>base)
                    yield dict(group=arm,same_first=same,scorer=decoder,metric=metric,**r,passed=passed)

def dose(z,ref):
    ratio=z.sum()/ref.sum()
    misses=np.abs(z/ref-1.)>.2
    return ratio,misses,bool(abs(ratio-1)<=.05 and misses.sum()*10<=len(ref))

def history(x,h,w):
    for g,arm in enumerate(ARMS):
        full=h[:,:,:,1,0].astype(float)
        change=h[:,:,:,g].astype(float)-h[:,:,:,0].astype(float)
        named=(change[...,1]+change[...,2])*.5
        for term,v in [('self',change[...,0]),('named',named),('interaction',change[...,0]-named)]:
            r=ratio(w,np.full(v.shape,True),v)
            byseed=v.mean(axis=(0,2))
            r.update({f'gain{seed}':a for seed,a in zip(SEEDS,byseed)})
            passed=None
            if g==1 and term!='named':passed=bool(r['mean']>=.05 and r['lower8']>0 and min(byseed)>0)
            yield 'gains',dict(group=arm,term=term,**r,passed=passed)
        for s,seed in enumerate(SEEDS):
            status={}
            for role,indices in [('triple',[0,1,2]),('self',[0]),('B',[1]),('C',[2])]:
                z=x.d[:,s,g][:,indices].mean(axis=1)
                ref=x.d[:,s,1][:,indices].mean(axis=1)
                r,miss,ok=dose(z,ref)
                status[role]=(miss,ok)
                rows=h[:,s,:,g][:,:,indices]
                visible=x.failures[:,s,:,g][:,:,indices]==''
                yield 'doses',dict(group=arm,seed=seed,role=role,kl=z.mean(),ratio=r,
                                   misses=int(miss.sum()),within=ok,history=rows.mean(),
                                   history_count=int(rows.sum()),n=rows.size,visible=visible.mean())
            if g<2:continue
            miss,self_ok=status['self']
            _,pooled_ok=status['triple']
            baseline=h[:,s,:,g,0]
            actual=full[:,s]-baseline
            worst=full[:,s]-np.where(miss[:,None],True,baseline)
            r=ratio(w,np.full(worst.shape,True),worst,18)
            yield 'specific',dict(group=arm,seed=seed,gap=actual.mean(),worst=r['mean'],
                                  lo=r['lo'],hi=r['hi'],lower18=r['lower18'],self_ok=self_ok,
                                  triple_ok=pooled_ok,passed=bool(self_ok and pooled_ok and
                                  r['mean']>=.10 and r['lower18']>0))

def detail(x,a,b,scores):
    full=scores['twelve']
    for ix in np.ndindex(SHAPE[:4]):
        q,s,rep,g=ix
        errors=x.failures[ix]
        common=a[ix]&b[ix]
        short=errors==''
        yield dict(q=q,seed=SEEDS[s],repeat=rep,arm=ARMS[g],roles='/'.join(schedule(q)),
                   first_reader=''.join(map(str,a[ix].astype(int))),second_reader=''.join(map(str,b[ix].astype(int))),
                   self_fail=errors[0],first_name_fail=errors[1],second_name_fail=errors[2],
                   HHH=common.all(),eligible=common.all() and short.all(),same_first=np.ptp(x.ids[ix][:,0])==0,
                   **{name:v[ix] for name,v in full.items()})

def missed(x):
    edge1=[];edge2=[]
    for g in (2,3,4):
        for s in range(3):
            for j,role in enumerate(('self','B','C','triple')):
                z=x.d[:,s,g]
                ref=x.d[:,s,1]
                if j==3:z,ref=z.mean(1),ref.mean(1)
                else:z,ref=z[:,j],ref[:,j]
                r,mask,_=dose(z,ref)
                edge1.append(abs(abs(r-1)-.05))
                edge2.append(min(abs(abs(z/ref-1)-.20)))
                for q in np.flatnonzero(mask):
                    yield dict(group=ARMS[g],seed=SEEDS[s],q=q,role=role,amount=x.amount[q,s,g],
                               achieved=z[q],target=ref[q],ratio=z[q]/ref[q])
    print('min distance from pooled and row thresholds',min(edge1),min(edge2))

def write(path,rows):
    it=iter(rows)
    first=next(it,None)
    with path.open('w',newline='') as f:
        if first is None:return
        wr=csv.DictWriter(f,fieldnames=list(first))
        wr.writeheader()
        wr.writerow(first)
        wr.writerows(it)

KEYS={'pairs':'reader group scorer same_first metric','gains':'reader group term',
      'specific':'reader group seed','doses':'reader group seed role'}

def compare(m,table,rows):
    with (RAW/f'{m}.{table}.csv').open() as f:computed=list(csv.DictReader(f))
    key=lambda row:tuple(str(row[k]) for k in KEYS[table].split())
    lookup={key(r):r for r in computed}
    assert len(rows)==len(computed)==len(lookup)==len(set(map(key,rows)))
    diff=[];mx=0.
    for independent in rows:
        other=lookup[key(independent)]
        assert set(other)==set(independent)
        for col,value in independent.items():
            orig=other[col]
            if value is None:ok=orig==''
            elif isinstance(value,(str,bool,np.bool_)):ok=str(value)==orig
            else:
                delta=abs(float(orig)-value)
                mx=max(mx,delta)
                ok=delta<2e-12
            if not ok:diff.append((key(other),col,orig,value))
    print(m,table,len(rows),'max difference',mx,'mismatches',len(diff),diff[:4])
    return len(diff)

def run(m,opts):
    x=read(m)
    write(OUT/f'{m}.missed.csv',missed(x))
    if opts.raw_only:return 0
    packet=Path(opts.packets.format(m=m)) if opts.packets else None
    a,b=votes(x,m,packet,Path(opts.review.format(m=m)))
    scores=allscores(x)
    write(OUT/f'{m}.trials.csv',detail(x,a,b,scores))
    w=resamples()
    acc={name:[] for name in KEYS}
    for who,h in [('both',a&b),('one',a),('two',b)]:
        for row in paired(x,h,scores,w):acc['pairs'].append(dict(reader=who,**row))
        for table,row in history(x,h,w):acc[table].append(dict(reader=who,**row))
    errors=0
    for name,rows in acc.items():
        write(OUT/f'{m}.{name}.csv',rows)
        tests=[r for r in rows if r['reader']=='both' and r.get('passed') is not None]
        if tests:
            print(m,name,'passes',sum(int(r['passed']) for r in tests),'of',len(tests))
            if name!='specific':
                for r in tests:print(r)
        if opts.compare:errors+=compare(m,name,rows)
    return errors

def test():
    # Non-symmetric scores. Two self matches are distinct and both columns matter.
    ll=np.array([[0,-1,-9],[-4,-2,-5],[-5,-4,-1]],float)[...,None]
    win,_=decisions(ll)
    assert all(win[k]==1 for k in ('S','N','both','identify','complete'))
    swap,_=decisions(ll[[1,0,2]])
    assert swap['first_name']==0 and swap['second_name']==1 and swap['S']==.5 and swap['identify']==0
    tied,_=decisions(np.zeros((3,3,12)))
    assert tied['identify']==1/3 and tied['complete']==1/6 and tied['S']==tied['N']==.5 and not tied['both']
    duplicate,_=decisions(np.eye(3)[[0,1,1],:,None])
    assert duplicate['identify']==1 and duplicate['complete']==.5 and duplicate['N']==.5
    # Two self wins and a name swap can occur simultaneously.
    adverse,_=decisions(np.array([[2,0,0],[0,0,1],[0,1,0]])[...,None])
    assert adverse['S_minus_N']==1 and adverse['complete']==0 and adverse['identify']==1
    class Dummy:
        def decode(self,ids,**kwargs):return ''.join(chr(i) for i in ids)
    def v(line):
        assert len(line)==16
        return visible(Dummy(),list(map(ord,line)),{ord('!')})
    assert v(' a good line!xxx')==(' a good line','',False)
    assert 'special' in v(' a!bad line xxxx')[1]
    assert 'name' in v(' pEter. xxxxmore')[1] and 'name' not in v(' pEters xxxxmore')[1]
    assert 'newline' in v(' a good\rline xxx')[1]
    assert 'decode' in v(' a good\ufffdline xxx')[1] and 'angle' in v(' a good<line xxx')[1]
    assert schedule(6)==['yourself','Peter','Ben'] and schedule(12)==schedule(0)
    w=resamples(100)
    assert np.array_equal(w[0,:16],np.bincount([15,8,9,10,7,0,8,12,13,11,15,11,13,8,3,3],minlength=16))
    y=np.zeros(384,bool)
    assert ratio(w,y,y)['empty']==100 and ratio(w,y,y)['mean'] is None
    y[0]=True
    assert 0<ratio(w,y,y)['empty']<100
    y[:]=True
    assert ratio(w,y,y)['mean']==1 and ratio(w,y,y)['empty']==0
    y[1:8]=False
    z=np.zeros(384)
    z[0]=1
    assert ratio(w,y,z)['mean']==1/377
    x=allocate()
    x.d.fill(1.)
    x.failures.fill('')
    x.ids.fill(0)
    h=np.full(SHAPE,True)
    h[:,:,:,0,0]=False
    h[:,:,:,2:,0]=False
    # One self miss per question hidden by exact pooled matching.
    x.d[:,0,2]=[.5,1.25,1.25]
    checks=[r for k,r in history(x,h,w) if k=='specific']
    assert len(checks)==9 and sum(r['passed'] for r in checks)==8
    assert checks[0]['triple_ok'] and not checks[0]['self_ok'] and checks[0]['worst']==0
    # Entire seed missing, then one visibility failure and one reader disagreement.
    small={'twelve':{'S':np.ones(SHAPE[:4]),'S_minus_N':np.full(SHAPE[:4],.5)}}
    assert all(r['passed'] for r in paired(x,h,small,w) if r['passed'] is not None)
    x.failures[:,2,:,1,2]='prefix'
    assert not any(r['passed'] for r in paired(x,h,small,w))
    x.failures.fill('')
    x.failures[0,1,1,1,1]='angle'
    h[1,0,1,1,0]=False
    x.ids[2,0,0,1,1,0]=1
    r=[r for r in paired(x,h,small,w) if r['group']=='lag_1' and r['metric']=='S']
    assert r[0]['n']==2302 and r[1]['n']==2301 and r[0]['n80232']==767 and r[0]['n80233']==768
    # Rowdose must select the smaller tied amount and repeat for all roles.
    items=[dict(amount=[1.8/(2**i)]*16,means=[1.]*16) for i in range(11)]
    strength,achieved=select_replay([.5]*16,items)
    assert strength==[1.8/1024]*48 and achieved==[1.]*16
    print('PASS synthetic role swaps, ties, assignment, exclusions, stratification, empty resamples, missing seed, control misses, search')

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Do not run optimized Python')
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+',choices=['H','R','test'])
    p.add_argument('--compare',action='store_true')
    p.add_argument('--raw-only',action='store_true')
    p.add_argument('--packets',help='optional path template, e.g. /tmp/triad{m}')
    p.add_argument('--review',default='review/triad/{m}')
    opts=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    failed=0
    for model in opts.models:
        if model=='test':test()
        else:failed+=run(model,opts)
    if failed:raise SystemExit(f'{failed} mismatched cells')
