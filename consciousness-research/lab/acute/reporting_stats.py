"""Build the anonymous report requests and map responses to both story pairs."""
import sys,json,gzip,math
from pathlib import Path
import numpy as np
from reporting import INPUT,file,tokenizer,panel,PAIRS,key,inputs,setup,WIDTH,FORMS
from triad_stats import data,codes,shuffle,masked,scores,SEEDS,write,bootstrap,counts
from trial_replay import compare

ROOT=Path('outputs/reporting')

def orientation(prompt,text,marked):
    # A marked tie is ordered by prompt in key(). Unmarked identical
    # alternatives are never credited beyond chance.
    if marked and text[0]==text[1]:return False
    return (prompt[0]>prompt[1])!=(text[0]>text[1])

def bank(m,stepwise=False,quality=None):
    d=data(m)
    a=d['display']
    keymap=codes(shuffle(masked(dict(all=a.ravel().tolist())),m),Path('review/triad')/m)
    good=np.array([keymap[v]==('H','H') for v in a[:,1].ravel()]).reshape(a[:,1].shape)
    inc=(good&d['passed'][:,1]).all(-1)
    active=np.argwhere(inc)
    assert inc.shape==(3,2,384) and len(active)==dict(H=794,R=193)[m]
    t=tokenizer(m,1)
    rows=panel(m,t)
    allkeys={tuple(z) for z in json.loads(Path('stranger_inputs.json').read_text())}
    observer=d['lp'][:,1]
    if stepwise:
        from incremental_stats import read
        observer=read(m)[0][:,1]
    gold=scores(observer.sum(-1))
    correct=[gold[v] for v in ('first_name','second_name','N')]
    examples=[]
    retok,concat=0,0
    for ix,(s,r,q) in enumerate(active.tolist()):
        z=d['ids'][s,1,r,q,:,:12]
        full=[w['text'] for w in rows[3*q:3*q+3]]
        choices=[t.decode(x.tolist(),clean_up_tokenization_spaces=False) for x in z]
        stable=[]
        for p,v,x in zip(full,choices,z.tolist(),strict=True):
            assert (q,v) in allkeys
            assert t.decode(t.encode(p)+x,skip_special_tokens=True,clean_up_tokenization_spaces=False)==p+v
            stable.append(t.encode(v,add_special_tokens=False)==x and t.encode(p+v)==t.encode(p)+x)
            retok+=t.encode(v,add_special_tokens=False)!=x
            concat+=t.encode(p+v)!=t.encode(p)+x
        for j,(i,k) in enumerate(PAIRS):
            if quality is not None:quality[ix,j]=stable[i] and stable[k] and choices[i]!=choices[k]
            prompt=[full[i],full[k]]
            text=[choices[i],choices[k]]
            for marked in [False,True] if not ix%8 else [False]:
                examples.append(dict(code=key(prompt,text,marked),index=ix,seed=SEEDS[s],rep=r,
                    question=q,pair=j,marked=marked,reverse=orientation(prompt,text,marked),tied=text[0]==text[1],implicit=correct[j][s,r,q]))
    print(m,'triples',len(active),'retokenization changes',retok,concat,
          'ties',sum(z['tied'] and not z['marked'] for z in examples),flush=True)
    return examples

def export(m):
    examples=bank(m)
    records=sorted(set(z['code'] for z in examples))
    print(m,len(records),'different requests before crossing order and target')
    INPUT.mkdir(exist_ok=True)
    file(m).write_text(json.dumps(records,ensure_ascii=False,separators=(',',':'))+'\n')

def parts(m):return [[k] for k in FORMS] if m=='H' else [FORMS]
def stem(m,which):return m+'.'+''.join(map(str,which))+'.reporting.'

def read(m,which,dev=None):
    t,letters,ids=setup(m,which)
    path=ROOT/(stem(m,which)+'txt.gz')
    out={}
    with ((dev/(m+'.reporting.txt')).open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,which=which,letters=letters,n=len(ids),batch=4 if dev else 32,width=WIDTH)
        seen={}
        def readout(x):
            r=take()
            assert r['ids']==x and r==seen.setdefault(tuple(x),r)
            a,b,best=r['z']
            w,l=r['best'],r['logsum']
            assert all(map(math.isfinite,(a,b,best,l))) and best>=max(a,b) and l>=best-1.e-12
            if w in letters:assert best==[a,b][letters.index(w)]
            mass=math.exp(a-l)+math.exp(b-l)
            assert 0<mass<=1+1e-10
            return a-b,int(w==letters[0])-int(w==letters[1]),mass
        seq=iter(ids)
        for form in which:
            for k in inputs(m):
                out[form,k]=np.array([readout(next(seq)) for _ in range(4)])
        assert next(seq,None) is None and take()==dict(complete=True) and not f.read()
    return out

def decode(log,reverse,tied):
    delta,letter,mass=log.T
    flip=np.array([1,-1,-1,1])*(-1 if reverse else 1)
    signed=delta*flip
    decision=math.fsum(signed)/4
    return dict(direct=.5 if tied else .5+.5*np.sign(decision),margin=decision,
                single=.5 if tied else .5+.5*np.sign(signed).mean(),
                compliant=abs(letter).mean(),unrestricted=(letter==flip).mean(),mass=mass.mean())

def compare_reports(examples,answers,draws):
    from ratio_bounds import bounds
    for f in FORMS:
        rows=[dict(**v,**decode(answers[f,v['code']],v['reverse'],v['tied'])) for v in examples]
        for marked in (False,True):
            for group in ('self','names'):
                selected=[x for x in rows if x['marked']==marked and (x['pair']==2)==(group=='names')]
                n=len(selected)
                assert n
                def vec(label):return np.asarray([x[label] for x in selected])
                assert len(set(vec('index')))*(2 if group=='self' else 1)==n
                y=vec('implicit')-vec('direct')
                topics=vec('question')//8
                den=draws@np.bincount(topics,minlength=48)
                num=draws@np.bincount(topics,weights=y*2,minlength=48)
                valid=den>0
                lo,hi,lower=bounds(num[valid],den[valid]*2,240)
                by_seed={str(s):y[vec('seed')==s].mean() for s in SEEDS}
                main=group=='self'
                qualified=None
                if main:
                    if marked:qualified=vec('direct').mean()>=.90
                    else:qualified=(y.mean()>=.10 and lower>0 and valid.all() and min(by_seed.values())>0
                                    and vec('compliant').mean()>=.90)
                yield dict(form=f,marked=marked,group=group,n=n,
                    **{key:vec(key).mean() for key in ['implicit','direct','single','compliant','unrestricted','mass','margin']},
                    above_chance=vec('direct').mean()-.5,gap=y.mean(),lo=lo,hi=hi,lower6=lower,
                    empty=int((~valid).sum()),**by_seed,passed=qualified)

def score(m,stepwise=False):
    examples=bank(m,stepwise)
    assert inputs(m)==sorted({z['code'] for z in examples})
    answers={k:v for which in parts(m) for k,v in read(m,which).items()}
    stats=list(compare_reports(examples,answers,counts(bootstrap('transfer'))))
    write(stats,ROOT/(m+('.stepwise' if stepwise else '.report')+'.csv'))
    primary=[z for z in stats if z['passed'] is not None]
    assert len(primary)==6
    for r in primary:print(m,*[r[k] for k in ('form','marked','direct','compliant','gap','lower6','passed')])
    print('conjunction',all(z['passed'] for z in primary))

def replay(m,which):
    prefix=stem(m,which)
    other=Path(str(ROOT)+'_replay')
    result=[compare(ROOT/(prefix+s),other/(prefix+s)) for s in ('txt.gz','environment.txt')]
    write(result,other/(prefix+'checks.csv'))
    for r in result:print(r['file'],r['bytes_first'],r['exact'])
    assert all(r['exact'] for r in result)

def test():
    letters=np.array([1,-1,-1,1],float)
    def trial(d):return np.column_stack((d,np.sign(d),np.ones(4)))
    assert decode(trial(letters),False,False)['direct']==1
    assert decode(trial(letters),True,False)['direct']==0
    assert decode(trial(letters),False,True)['direct']==.5
    for d in [[8,8,8,8],[1,2,1,2],[2,2,4,4]]:
        assert decode(trial(d),False,False)['direct']==.5
    w=counts(bootstrap('transfer'))[:500]
    population=[]
    evidence={}
    for seed in SEEDS:
        for j in range(48):
            for k in range(3):
                for marked in [True,False]:
                    population.append(dict(marked=marked,seed=seed,pair=k,question=j*8,
                        index=seed*48+j,implicit=1,code=str(marked),reverse=False,tied=False))
    for f in FORMS:
        evidence[f,'True']=trial(letters)
        evidence[f,'False']=trial(np.ones(4))
    def passing():return [r['passed'] for r in compare_reports(population,evidence,w) if r['group']=='self']
    assert passing()==[True]*6
    evidence[3,'False']=trial(letters)
    evidence[1,'True']=trial(-letters)
    assert passing()==[True,False,True,True,False,True]
    print('PASS order, target, ties, nuisance terms, wrong tag and strongest report')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':print('validated',len(read(m,FORMS,Path(sys.argv[2]))))
    elif sys.argv[2]=='export':export(m)
    elif sys.argv[2]=='replay':
        for which in parts(m):replay(m,which)
    elif sys.argv[2]=='check':read(m,list(map(int,sys.argv[3])))
    else:
        assert sys.argv[2] in ['score','stepwise']
        score(m,sys.argv[2]=='stepwise')
