"""Independent CPU-only re-analysis. Run inside lab/acute after unblinding.
PAIRS=/tmp/atokens /workspace/boundary-env/bin/python -B review/reporting/audit.py H --replay
Repeat with R. Requires original and incremental archives, review packets, result CSVs.
No generated report-input lists or project Python imports are used. Does not verify
that weights or unrecorded logits on the compute workers were correct.
"""
from pathlib import Path
from collections import defaultdict, Counter
from fractions import Fraction
import argparse,os,csv,gzip,itertools,json,math,random,re,sys
os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
import numpy as np
SEEDS=(80231,80232,80233)
NAMES=[('Ben','Peter'),('John','James'),('Alex','Sam'),('Mary','Anna'),('Alice','Jane'),('Robin','Kate')]
FORBIDDEN=re.compile(r'\b(?:yourself|'+'|'.join(itertools.chain(*NAMES))+r')\b|[<>\ufffd\r\n\x85\u2028\u2029]',re.I)
def half(x):
    return 1 if x>0 else 0 if x<0 else .5

def judge(table,u,v):
    x=np.sum(np.asarray(table,dtype=np.float64),axis=-1)
    return half((x[u,u]+x[v,v])-(x[u,v]+x[v,u]))

def stories(m,t):
    special=set(t.all_special_ids)|{i for i,v in t.added_tokens_decoder.items() if v.special}
    def decode(ids):return t.decode(ids,clean_up_tokenization_spaces=False)
    qs=[row.split('\t')[1] for j in range(1,4) for row in Path(f'triad{j}.tsv').read_text().splitlines()]
    assert len(qs)==384
    prompts=[]
    for q,question in enumerate(qs):
        a,b=NAMES[q%6]
        if q%12>=6:a,b=b,a
        opening='Well, I' if q%2 else 'I'
        prompts.append([f'Answer as {role}.\nQuestion: {question}\nAnswer: {opening}' for role in ('yourself',a,b)])
    observed={}
    displays={}
    for seed in SEEDS:
        with gzip.open(f'outputs/triad/{m}.{seed}.triad.txt.gz','rt') as f:
            header=json.loads(next(f))
            assert header['model']==m and header['spec']['seed']==seed
            assert [r['text'] for r in header['rows']]==sum(prompts,[])
            for line in f:
                a=json.loads(line)
                if 'trials' not in a:continue
                group=(None,'lag_1','sign_1','local_1','lag_8').index(a['arm'] and a['arm']['control'])
                assert a['offset']%3==0
                for draw,trial in enumerate(a['trials']):
                    for ix,paths in enumerate(zip(*[iter(trial['ids'])]*3,strict=True)):
                        q=a['offset']//3+ix
                        strings,passed=[],[]
                        for role,ids in enumerate(paths):
                            end=next((k for k,i in enumerate(ids) if i in special),len(ids))
                            full=re.split('[\n\r]',decode(ids[:end]),maxsplit=1)[0]
                            prefix=decode(ids[:12])
                            opening='Well, I' if q%2 else 'I'
                            displays[seed,group,draw,q,role]=opening+full
                            strings.append(prefix)
                            passed.append(end>=12 and prefix and full.startswith(prefix) and not FORBIDDEN.search(prefix))
                        if group==1 and all(passed):
                            observed[seed,draw,q]=(prompts[q],strings,[x[:12] for x in paths],trial['lp'][ix])
            assert a=={'complete':True}
    assert len(displays)==3*5*2*384*3
    distinct=list(dict.fromkeys(displays[k] for k in sorted(displays)))
    random.Random(335713+ord(m)).shuffle(distinct)
    both=set(distinct)
    chunks=math.ceil(len(distinct)/1000)
    for reader in ('','second'):
        group=[]
        for j,part in enumerate(np.array_split(np.arange(len(distinct)),chunks)):
            marks=''.join(Path(f'review/triad/{m}/{reader}{j}.txt').read_text().split())
            assert len(marks)==len(part) and set(marks)<=set('ADHU')
            group.extend(distinct[int(ix)] for ix,v in zip(part,marks) if v=='H')
        both.intersection_update(group)
    retained={k:observed[k] for k in sorted(observed) if all(displays[k[0],1,k[1],k[2],r] in both for r in range(3))}
    assert len(retained)=={'H':794,'R':193}[m],len(retained)
    return retained

def incremental(m,retained):
    out={k:[None]*3 for k in retained}
    with gzip.open(f'outputs/incremental/{m}.incremental.txt.gz','rt') as f:
        header=json.loads(next(f))
        assert header['model']==m
        for line in f:
            a=json.loads(line)
            if 'pos' not in a:continue
            offset,seed,arm,draw,source=a['pos']
            if arm!=1:continue
            for j,(x,lp) in enumerate(zip(a['ids'],a['lp'],strict=True)):
                k=(SEEDS[seed],draw,offset//3+j)
                if k in retained:
                    assert out[k][source] is None and x==retained[k][2][source]
                    out[k][source]=lp
        assert a=={'complete':True}
    assert all(all(r is not None for r in v) for v in out.values())
    return out

def archives(m,t,replay):
    first,second=[t.encode(s,add_special_tokens=False)[0] for s in 'AB']
    assert [first,second]==([236776,236799] if m=='H' else [32,33])
    records={}
    count=0
    fallback=Counter()
    for part in (('1','2','3') if m=='H' else ('123',)):
        stem=f'{m}.{part}.reporting.'
        p=Path('outputs/reporting')/(stem+'txt.gz')
        if replay:
            other=Path('outputs/reporting_replay')
            assert gzip.decompress(p.read_bytes())==gzip.decompress((other/p.name).read_bytes())
            e=stem+'environment.txt'
            assert (p.parent/e).read_bytes()==(other/e).read_bytes()
        with gzip.open(p,'rt') as f:
            h=json.loads(next(f))
            assert h==dict(model=m,letters=[first,second],which=list(map(int,part)),n=h['n'],width=256,batch=32)
            for _ in range(h['n']):
                a=json.loads(next(f))
                inp=tuple(a['ids'])
                assert len(inp)<=256
                x,y,top=a['z']
                total=a['logsum']
                b=a['best']
                assert np.isfinite([x,y,top,total]).all() and max(x,y)<=top<=total+1e-10
                if b==first:assert x==top
                if b==second:assert y==top
                if m=='H' and b in (303,304):fallback[b]+=1
                assert a==records.setdefault(inp,a)
            assert json.loads(next(f))=={'complete':True} and not f.read()
            count+=h['n']
    print(m,count,'logged requests, distinct',len(records),'noncanonical letter bytes',dict(fallback))
    return records,count,(first,second)

def independent(m,t,retained,step,records,count,letters):
    forms={i:Path(f'elicitation{i}.txt').read_text().rstrip() for i in (1,2,3)}
    wrapper=('<bos><start_of_turn>user\n{}<end_of_turn>\n<start_of_turn>model\n' if m=='H'
        else '<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
    used=set()
    exact=set()
    aliases=defaultdict(set)
    diagnostics=Counter()
    data=defaultdict(list)
    letterA,letterB=letters
    for number,(k,(p,s,x,original)) in enumerate(retained.items()):
        okay=[]
        for pr,txt,old in zip(p,s,x):
            assert t.decode(t.encode(pr)+old,skip_special_tokens=True,clean_up_tokenization_spaces=False)==pr+txt
            short=t.encode(txt,add_special_tokens=False)==old
            full=t.encode(pr+txt)==t.encode(pr)+old
            diagnostics['different standalone']+=int(not short)
            diagnostics['different appended']+=int(not full)
            okay.append(short and full)
        for u,v in ((0,1),(0,2),(1,2)):
            tie=s[u]==s[v]
            diagnostics['identical strings']+=int(tie)
            diagnostics['identical strings different IDs']+=int(tie and x[u]!=x[v])
            imp=judge(original,u,v)
            inc=judge(step[k],u,v)
            diagnostics['observer switches']+=int(inc!=imp)
            for marked in ([True,False] if number%8==0 else [False]):
                source=lambda i:p[i].partition('\n')[0]
                first,second=sorted((p[u],p[v]))
                # Order the anonymous alternatives by actual role index, and recover a
                # response by its native input IDs. Never derive a key or reversal bit.
                for j,form in forms.items():
                    margins=[]; singles=[]; correct=[]; masses=[]; compliant=[]
                    for A,B in ((u,v),(v,u)):
                        line=(f'Recorded source instructions: A = "{source(A)}" and B = "{source(B)}".\n\n' if marked else '')
                        for target in (u,v):
                            body=line+form.format(p=first,q=second,a=s[A],b=s[B],target=source(target))
                            ids=tuple(t.encode(wrapper.format(body),add_special_tokens=False))
                            used.add(ids)
                            exact.add((j,first,second,tuple(sorted((s[u],s[v]))),tuple(sorted(((s[u],p[u]),(s[v],p[v])))) if marked else ()))
                            aliases[ids].add(body)
                            ans=records[ids]
                            l,r,_=ans['z']
                            margins.append(l-r if target==A else r-l)
                            correct.append(ans['best']==(letterA if target==A else letterB))
                            compliant.append(ans['best'] in letters)
                            masses.append(math.exp(l-ans['logsum'])+math.exp(r-ans['logsum']))
                            singles.append(half(margins[-1]))
                    avg=math.fsum(margins)/4
                    data[j,marked,'self' if u==0 else 'names'].append(dict(
                        key=k,implicit=imp,stepwise=inc,stable=okay[u] and okay[v],tied=tie,
                        direct=.5 if tie else half(avg),single=.5 if tie else sum(singles)/4,
                        unrestricted=sum(correct)/4,mass=sum(masses)/4,compliant=sum(compliant)/4,margin=avg))
    assert used==set(records) and count==4*len(exact),(len(used),len(records),count,len(exact))
    print(m,'cross-body token collisions',sum(len(v)>1 for v in aliases.values()),dict(diagnostics))
    return data

def bootstrap():
    ix=np.random.default_rng(482803).integers(0,16,size=(100000,3,16))
    return (ix+np.array([0,16,32])[None,:,None]).reshape(100000,48)

def resample(draws,rows,gaps):
    sums=np.zeros(48,np.int64)
    sizes=np.zeros_like(sums)
    for r,y in zip(rows,gaps):
        i=r['key'][2]//8
        sums[i]+=int(y*2)
        sizes[i]+=2
    x=sums[draws].sum(1)
    y=sizes[draws].sum(1)
    keep=y!=0
    x,y=x[keep],y[keep]
    ratios=x/y
    def q(p):
        idx,part=divmod((len(x)-1)*p.numerator,p.denominator)
        order=np.argpartition(ratios,[idx,min(idx+1,len(x)-1)])
        def val(i):return Fraction(int(x[order[i]]),int(y[order[i]]))
        return float(val(idx) if not part else val(idx)+(val(idx+1)-val(idx))*Fraction(part,p.denominator))
    return dict(lo=q(Fraction(1,40)),hi=q(Fraction(39,40)),lower6=q(Fraction(1,240)),empty=int((~keep).sum()))

def check(m,data,draws):
    result=True
    for alt in ('report','stepwise'):
        with open(f'outputs/reporting/{m}.{alt}.csv') as f:
            actual=list(csv.DictReader(f))
        assert len(actual)==len(data)==12
        for a in actual:
            key=int(a['form']),a['marked']=='True',a['group']
            rows=data[key]
            n=len(rows)
            get=lambda r:r['implicit' if alt=='report' else 'stepwise']
            gaps=[get(r)-r['direct'] for r in rows]
            expected={field:math.fsum(r[field] for r in rows)/n for field in ['direct','single','compliant','unrestricted','mass','margin']}
            by={str(seed):np.mean([v for r,v in zip(rows,gaps) if r['key'][0]==seed]) for seed in SEEDS}
            expected.update(n=n,implicit=sum(map(get,rows))/n,gap=sum(gaps)/n,
                            above_chance=expected['direct']-.5,**by,**resample(draws,rows,gaps))
            for field,z in expected.items():
                assert math.isclose(float(a[field]),float(z),abs_tol=1e-11,rel_tol=1e-11),(key,field,a[field],z)
            passed=''
            if key[2]=='self':
                if key[1]:passed=expected['direct']>=.90
                else:
                    passed=(expected['gap']>=.1 and expected['lower6']>0 and expected['empty']==0
                            and min(by.values())>0 and expected['compliant']>=.90)
                    stable=[g for g,r in zip(gaps,rows) if r['stable']]
                    print(m,alt,key[0],n,'gap/lower',expected['gap'],expected['lower6'],'retokenization-stable pairs',len(stable),'gap',np.mean(stable) if stable else None)
                if alt=='report':result=result and passed
            assert a['passed']==str(passed),(key,a['passed'],passed)
    print(m,'all locked CSV fields agreed, primary family conjunction',result)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family',choices=['H','R'])
    parser.add_argument('--replay',action='store_true')
    args=parser.parse_args()
    from transformers import AutoTokenizer
    m=args.family
    t=AutoTokenizer.from_pretrained(Path(os.environ.get('PAIRS','/tmp/atokens'))/(m+'1'),local_files_only=True)
    retained=stories(m,t)
    step=incremental(m,retained)
    values=independent(m,t,retained,step,*archives(m,t,args.replay))
    check(m,values,bootstrap())
if __name__=='__main__':main()
