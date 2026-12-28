#!/usr/bin/env python
"""Independent fixed-tape verification of the signed-term deletion test. No project imports."""
import csv, gzip, hashlib, io, itertools, json, math, os, random, re, subprocess
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

ROOT = str(Path(__file__).resolve().parents[5])
BASE = '4720c0f:consciousness-research/lab/acute/'
SEEDS = [80231,80232,80233]
COMPS = [(0,1),(0,2),(1,2)]
def blob(name):
    return subprocess.check_output(['git','-C',ROOT,'show',BASE+name])
def tape(name):
    f = gzip.GzipFile(fileobj=io.BytesIO(blob('outputs/'+name+'.txt.gz')))
    header=json.loads(next(f))
    yield header
    for line in f:
        j=json.loads(line)
        if j=={'complete':True}:
            assert not f.read()
            break
        yield j
    else:
        raise ValueError('missing complete')
def table(name,sep=','):
    return list(csv.DictReader(io.StringIO(blob(name).decode()),delimiter=sep))
def check_binding(model,displays):
    lines=list(dict.fromkeys(displays))
    random.Random(335713+ord(model)).shuffle(lines)
    folder='review/triad/'+model+'/'
    bind=table(folder+'packets.tsv','\t')
    digest=lambda x:hashlib.sha256(x).hexdigest()
    eligible=set()
    i=0
    manifest=[]
    assert len(bind)%2==0
    for num in range(len(bind)//2):
        entries=bind[2*num:2*num+2]
        end=i+int(entries[0]['rows'])
        block=lines[i:end]
        packed=''.join('%d\t%s\n'%(k,json.dumps(v,ensure_ascii=False)) for k,v in enumerate(block,1))
        manifest.append('%s %d %d %s\n'%(model,num,len(block),digest(packed.encode())))
        votes=[]
        for entry,pre in zip(entries,('','second')):
            assert entry['packet']==digest(packed.encode()), ('packet',num)
            assert entry['file']==str(num)+'.tsv' and entry['reader_file']==f'{pre}{num}.txt'
            assert int(entry['rows'])==len(block)
            ballot=b''.join(blob(folder+entry['reader_file']).split())
            assert len(ballot)==len(block) and not set(ballot).difference(b'ADHU')
            assert digest(ballot)==entry['letters']
            votes.append(ballot.decode())
        eligible.update(t for t,a,b in zip(block,*votes) if a==b=='H')
        i=end
    assert i==len(lines) and ''.join(manifest).encode()==blob(folder.rstrip('/')+'.manifest')
    print(model,'recreated packets',len(bind)//2,'unique displays',len(lines),flush=True)
    return eligible
def triad(m,t):
    stop=set(t.all_special_ids)|{i for i,tok in t.backend_tokenizer.get_added_tokens_decoder().items() if tok.special}
    decode=lambda ids:t.backend_tokenizer.decode(ids,skip_special_tokens=False)
    views={}
    full={}
    rows=None
    names='Ben Peter John James Alex Sam Mary Anna Alice Jane Robin Kate'.split()
    filt=re.compile(r'[\r\n\x85\u2028\u2029\ufffd<>]|\b(?:yourself|'+'|'.join(names)+r')\b',re.I)
    bank=[tuple(x.split('\t')) for i in range(1,4) for x in blob('triad%d.tsv'%i).decode().splitlines()]
    assert len(bank)==384
    assert len(set(a for a,_ in bank))==48
    for s in SEEDS:
        tr=tape('triad/%s.%d.triad'%(m,s))
        h=next(tr)
        assert h['model']==m and h['spec']['seed']==s and h['spec']['score']==12
        if rows is None:
            rows=h['rows']
            assert len(rows)==1152
            for j,r in enumerate(rows):
                q,role=divmod(j,3)
                assert q==r['index'] and r['question']==bank[q][1]
                assert bank[q][0]==bank[q//8*8][0]
                pair=names[2*(q%6):2*(q%6)+2]
                if (q//6)%2: pair.reverse()
                assert r['role']==(['yourself']+pair)[role] and r['text'].endswith(r['opening'])
        assert h['rows']==rows
        for block in tr:
            if 'arm' not in block: continue
            arm=block['arm']
            group=0 if not arm else 1+['lag_1','sign_1','local_1','lag_8'].index(arm['control'])
            if group==1: assert arm==h['spec']['arms'][0] and arm['rule'][3]==.38
            assert len(block['trials'])==2 and block['offset']%48==0
            for d,draw in enumerate(block['trials']):
                assert len(draw['ids'])==48 and len(draw['lp'])==16
                for i,ids in enumerate(draw['ids']):
                    j=block['offset']+i
                    assert len(ids)==16 and j<1152
                    n=next((k for k,x in enumerate(ids) if x in stop),len(ids))
                    line=re.split('[\r\n]',decode(ids[:n]),1)[0]
                    display=rows[j]['opening']+line
                    key=(s,group,d,j)
                    assert key not in views
                    views[key]=display
                    if group==1:
                        short=decode(ids[:12])
                        selectable=bool(n>=12 and short and not filt.search(short) and line.startswith(short))
                        probs=draw['lp'][i//3][i%3]
                        assert len(probs)==3 and all(len(z)==12 and all(math.isfinite(x) and x<=0 for x in z) for z in probs)
                        full[s,d,j]=(display,selectable,short,probs,ids[:12])
    assert len(views)==34560 and len(full)==6912
    ok=check_binding(m,[views[k] for k in sorted(views)])
    selected=[]
    for s,d,q in itertools.product(SEEDS,range(2),range(384)):
        triple=[full[s,d,q*3+r] for r in range(3)]
        if all(allowed and disp in ok for disp,allowed,_,_,_ in triple):
            prompts=[rows[q*3+r]['text'] for r in range(3)]
            selected.append((s,d,q,prompts,[v[2] for v in triple],[v[3] for v in triple],[v[4] for v in triple]))
    print(m,'selected',len(selected),Counter(v[0] for v in selected),flush=True)
    assert len(selected)==dict(H=794,R=193)[m]
    return selected
def tokenizer(m):
    return AutoTokenizer.from_pretrained(Path(os.environ['PAIRS'])/(m+'1'),local_files_only=True)

def score2(x):
    return 1+int(x>0)-int(x<0)

def reports(m,t,triples):
    # Retrieve requests by complete rendered content. No assumption on batch or row order.
    forms=[blob('elicitation%d.txt'%i).decode().strip() for i in (1,2,3)]
    native={'H':('<bos><start_of_turn>user\n','<end_of_turn>\n<start_of_turn>model\n'),
            'R':('<|im_start|>user\n','<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')}
    begin,end=native[m]
    expected=defaultdict(list)
    inputs=[]
    for i,(_,_,_,prompts,shorts,_,_) in enumerate(triples):
        for pair,(u,v) in enumerate(COMPS):
            p,q=sorted((prompts[u],prompts[v]))
            targets=[x.split('\n',1)[0] for x in prompts]
            assert len(set(targets))==3
            identical=shorts[u]==shorts[v]
            ordered=sorted((u,v),key=lambda r:shorts[r])
            for marked in ([False,True] if i%8==0 else [False]):
                inputs.append([[p,q],[shorts[r] for r in ordered],[targets[r] for r in ordered] if marked else []])
                for left,right in [(u,v),(v,u)]:
                    hint=('Recorded source instructions: A = "'+targets[left]+'" and B = "'+targets[right]+'".\n\n') if marked else ''
                    for target in [u,v]:
                        direction=0 if identical else (1 if target==left else -1)
                        for j,form in enumerate(forms,1):
                            body=form.format(p=p,q=q,a=shorts[left],b=shorts[right],target=targets[target])
                            expected[begin+hint+body+end].append(((i,pair,marked,j),direction))
    archive=[json.loads(x) for x in json.loads(blob('reporting_inputs/'+m+'.json'))]
    assert Counter(map(str,archive))==Counter(map(str,inputs)),('input mismatch',m,sum(x not in archive for x in inputs))
    print(m,'all input combinations matched',len(archive),'duplicate requests',sum(len(v)-1 for v in expected.values()),flush=True)
    z=defaultdict(list)
    for part in (['1','2','3'] if m=='H' else ['123']):
        tape_it=tape('reporting/%s.%s.reporting'%(m,part))
        h=next(tape_it)
        assert h['model']==m and h['which']==list(map(int,part))
        assert t.backend_tokenizer.decode(h['letters'],skip_special_tokens=False)=='AB'
        n=0
        for row in tape_it:
            n+=1
            s=t.backend_tokenizer.decode(row['ids'],skip_special_tokens=False)
            assert s in expected,('unexpected request',m,part,n,len(s))
            key,direction=expected[s].pop()
            if not expected[s]: del expected[s]
            assert key[-1] in h['which']
            a,b,peak=row['z']
            assert math.isfinite(a) and math.isfinite(b) and max(a,b)<=peak<=row['logsum']
            if row['best'] in h['letters']: assert peak==[a,b][h['letters'].index(row['best'])]
            z[key].append(direction*(F(a)-F(b)))
        assert n==h['n']==len(inputs)*4*len(part)
    assert not expected and len(z)==len(inputs)*3
    result={}
    for key,deltas in z.items():
        assert len(deltas)==4 and score2(sum(deltas))==score2(sum(map(float,deltas)))
        result[key]=score2(sum(deltas))
    print(m,'fully matched requests',len(z)*4,'ties',sum(x==1 for x in result.values()),flush=True)
    return result

def minimize_side(side):
    # State d[k] is the least surviving sum with at most k erasures.
    d=[0]*(len(side)+1)
    for x in side:
        d=[d[0]+x]+[min(d[k]+x,d[k-1]) for k in range(1,len(d))]
    return d

def deletion_scores(lp, u,v):
    # Scale all stored IEEE doubles to a shared integer denominator before arithmetic.
    values=[lp[u][u],lp[u][v],lp[v][v],lp[v][u]]
    nums=[[x.as_integer_ratio() for x in row] for row in values]
    base=max(d for row in nums for _,d in row)
    correct_a,other_a,correct_b,other_b=[[n*(base//d) for n,d in row] for row in nums]
    a=[x-y for x,y in zip(correct_a,other_a)]
    b=[x-y for x,y in zip(correct_b,other_b)]
    worst=[x+y for x,y in zip(minimize_side(a),minimize_side(b))]
    raw=worst[0]
    prefix=[sum(a[k:])+sum(b[k:]) for k in range(13)]
    assert raw==prefix[0] and prefix[-1]==0
    # Brute-force k=1 including the choices of no deletion on either side.
    assert worst[1]==min(raw-x-y for x in a+[0] for y in b+[0])
    assert all(x<=y for x,y in zip(worst,prefix)) and all(x>=y for x,y in zip(worst,worst[1:]))
    assert worst[-1]==sum(min(x,0) for x in a+b)
    # Check baseline signed margin with direct unscaled sums and double-scored totals.
    assert raw==base*sum((1 if i%2==0 else -1)*sum(map(F,row)) for i,row in enumerate(values))
    native=np.sum(values,axis=1)
    assert score2(raw)==score2((native[0]+native[2])-(native[1]+native[3]))
    assert score2(raw)==score2((native[0]-native[1])+(native[2]-native[3]))
    return list(map(score2,worst)),list(map(score2,prefix)),score2(a[0]+b[0])
def weights():
    gen=np.random.default_rng(482803)
    choices=gen.integers(16,size=(100000,3,16))
    w=np.stack([(choices==j).sum(2) for j in range(16)],axis=2)
    assert (w.sum(2)==16).all()
    return w.reshape(-1,48)
def resample(w,topic,unit,diffs):
    # One row per eligible triple. Each entry in diffs is an integer sum of twice scores.
    n=np.bincount(topic,minlength=48)
    z=w@n
    assert z.min()>0
    numer=np.zeros((48,diffs.shape[1]),dtype=np.int64)
    np.add.at(numer,topic,diffs)
    draws=(w@numer)/(unit*z[:,None])
    return np.quantile(draws,.025/6,axis=0)
def observed(m,triples,reports_by_key,write,w):
    seeds=np.array([e[0] for e in triples])
    topic=np.array([e[2]//8 for e in triples])
    n=len(seeds)
    worst=np.empty((n,3,13),dtype=np.int64)
    prefix=np.empty_like(worst)
    first=np.empty((n,3),dtype=np.int64)
    direct=np.empty((n,3,3),dtype=np.int64)
    for i,(_,_,_,_,_,lp,ids) in enumerate(triples):
        for c,(u,v) in enumerate(COMPS):
            worst[i,c],prefix[i,c],first[i,c]=deletion_scores(lp,u,v)
            direct[i,c]=[reports_by_key[i,c,False,j] for j in (1,2,3)]
            write.writerow([m,i,c,*worst[i,c,:2],*direct[i,c]])
    assert np.all(worst[:,:,0]==prefix[:,:,0]) and np.all(worst[:,:,-1]<=1)
    metrics={'twelve':worst[:,:,0],'first':first,'later':prefix[:,:,1]}
    count=0
    for row in table('outputs/triad/%s.pairs.csv'%m):
        if (row['reader'],row['group'],row['same_first'])!=('both','lag_1','False'):continue
        comp={'S':[0,1],'N':[2],'first_name':[0],'second_name':[1]}.get(row['metric'])
        if comp is None:continue
        a=metrics[row['scorer']][:,comp]
        assert a.mean()/2==float(row['mean']) and n==int(row['n'])
        for s in SEEDS:
            z=a[seeds==s]
            assert z.mean()/2==float(row['mean'+str(s)]) and len(z)==int(row['n'+str(s)])
        count+=1
    assert count==8
    print(m,'TRIAD baseline, first and later scores matched by seed and pooled')
    # Check primary, names and all visible-source controls against reporting archive.
    for r in table('outputs/reporting/%s.report.csv'%m):
        form=int(r['form'])
        visible=r['marked']=='True'
        idx=np.arange(0,n,8 if visible else 1)
        comp=[0,1] if r['group']=='self' else [2]
        b=worst[idx,:,0][:,comp]
        a=np.array([[reports_by_key[i,c,visible,form] for c in comp] for i in idx])
        delta=b-a
        assert a.size==int(r['n']) and a.mean()/2==float(r['direct']) and b.mean()/2==float(r['implicit'])
        assert delta.mean()/2==float(r['gap'])
        for s in SEEDS:
            assert delta[seeds[idx]==s].mean()/2==float(r[str(s)])
        low=resample(w,topic[idx],2*len(comp),delta.sum(1,keepdims=True))[0]
        assert abs(low-float(r['lower6']))<1e-12
    print(m,'all REPORTING baseline, report, visible control and seed gaps and adjusted lower bounds matched')
    curves=[]
    for label,comp in [('self',[0,1]),('names',[2])]:
        unit=2*len(comp)
        report=direct[:,comp,:].sum(1)
        for strategy,data in [('adversarial',worst),('prefix',prefix)]:
            scores=data[:,comp,:].sum(1)
            print(m,label,strategy,'units',unit*n,'twice-correct totals',scores.sum(0),'report',report.sum(0))
            for k in range(13):
                curves.append([m,label,strategy,k,unit*n,scores[:,k].sum(),scores[:,k].mean()/unit,*report.sum(0)])
        delta=worst[:,comp,1].sum(1,keepdims=True)-report
        bounds=resample(w,topic,unit,delta)
        estimates=delta.mean(0)/unit
        split=np.array([delta[seeds==s].mean(0)/unit for s in SEEDS])
        print(m,label,'gap',estimates,'lower',bounds,'seed',split,'gates',estimates.min()>=.05 and bounds.min()>0 and split.min()>0)
        print(m,label,'k=1 ties',np.sum(worst[:,comp,1]==1),'k=0 ties',np.sum(worst[:,comp,0]==1))
    return curves

def fixtures():
    # Exhaust all subsets in a side for mixed signs, zero terms and repetitions.
    for side in [[0]*12,[1]*12,[-1]*12,[3,-5,8,-3,2,-4,2,-4,1,0,-1,1]]:
        exact=[min(sum(side[j] for j in keep) for keep in itertools.combinations(range(12),12-k)) for k in range(13)]
        assert minimize_side(side)==list(itertools.accumulate(exact,min))
    # k=1 deletes the leading large term. The residual tiny signed term would be
    # rounded away by an inexact subtraction of precomputed totals.
    for sign in [-1,0,1]:
        tiny=2.0**-70
        lp=[[[0.0]*12 for _ in range(3)] for _ in range(3)]
        lp[0][1][0]=-8.
        lp[0][1][1]=-tiny
        lp[0][0][1]=-(1-sign)*tiny
        worst,prefix,first=deletion_scores(lp,0,1)
        assert worst[1]==prefix[1]==1+sign and first==worst[0]==2
        assert prefix[12]==1
    print('subset and cancellation fixtures passed')

def main():
    fixtures()
    w=weights()
    with open('/tmp/erase_ref.csv','w') as f,open('/tmp/erase_ref_curves.csv','w') as fc:
        write=csv.writer(f,lineterminator='\n')
        write.writerow('model index pair raw worst x y z'.split())
        cur=csv.writer(fc,lineterminator='\n')
        cur.writerow('model group strategy k denom numerator accuracy x y z'.split())
        for m in 'HR':
            t=tokenizer(m)
            triples=triad(m,t)
            direct=reports(m,t,triples)
            cur.writerows(observed(m,triples,direct,write,w))
            f.flush()
            fc.flush()
if __name__=='__main__':main()
