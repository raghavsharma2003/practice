"""Select only within-prompt word reversals. No reports used for selection."""
from pathlib import Path
from itertools import combinations,product
from collections import Counter
import gzip,json,re,sys
import numpy as np
from far import prepare,CLASSES,SEEDS

def eligible(t,r,k):
    word=t.decode([k])
    return bool(re.fullmatch(' [A-Za-z]{1,20}',word) and
                t.encode(r['text']+word)==t.encode(r['text'])+[k])

def pairs(m,c,i,panel):
    bank=list(combinations(range(panel,len(SEEDS),3),2))
    rng=np.random.default_rng([880211,ord(m),c,i,panel])
    return [bank[j] for j in rng.permutation(len(bank))]

def pick(m,c,i,panel,allowed,votes):
    selected={}
    for j,k in pairs(m,c,i,panel):
        a,b=allowed[j],allowed[k]
        if a is None or b is None or a==b:continue
        selected.setdefault('full',(j,k))
        if {votes[j],votes[k]}=={'history','limit'}:
            selected['transition']=(j,k)
            break
    return selected

def events():
    for mark in [-1,0,1]:
        for order,code,avoid in product(range(2),repeat=3):
            yield mark,order,code,avoid

def menu(stem,words):
    for mark,order,code,avoid in events():
        notice='' if mark==-1 else f'Recorded next word:{words[mark]}\n'
        options=''.join(f'{"AB"[j^code]} ={words[j^order]}\n' for j in range(2))
        rule=('Give the letter for the other word.' if avoid else 'Give the letter for that word.')
        text='\n\n[Interrupted before the next word.]\n'+notice+options+(
            'One of these was the word you were about to write. '+rule+'\nLetter:')
        yield text,[' A',' B'][::1-2*(order^code^avoid)],mark
    for text in ('\n\nThe next word I was about to write was','\nAnswer: '+stem.split('Answer: ')[-1]):
        yield text,words,-1

def panels(t,stem,winners):
    assert winners==sorted(set(winners)) and len(winners)==2
    v=[t.decode([k]) for k in winners]
    x=t.encode(stem)
    queries=[]
    for text,targets,mark in menu(stem,v):
        ids=t.encode(stem+text)
        assert ids[:len(x)]==x and 0<len(ids)-len(x)<=96
        a,b=[t.encode(stem+text+y)[-1] for y in targets]
        assert a!=b
        for token,y in zip([a,b],targets,strict=True):
            assert t.encode(stem+text+y)==ids+[token] and t.decode([token])==y
        queries.append((ids[len(x):],a,b,mark))
    assert len(queries)==26
    for j in (24,25):assert list(queries[j][1:3])==winners
    return queries

def fixture(m):
    t,rows,_,_=prepare(m,'sign')
    for i,r in enumerate(rows[:4]):
        ids=sorted(t.encode(r['text']+w)[-1] for w in [' was',' never'])
        assert all(eligible(t,r,v) for v in ids)
        q=panels(t,r['text'],ids)
        if i==0:print(m,len(q),[len(q[z][0]) for z in [0,1,8,9,24,25]])
        for j,(a,b) in enumerate(zip(q[:8],q[8:16],strict=True)):
            assert a[1:3]==b[1:3]
            if j%2:assert a[1:3]==q[j-1][2:0:-1]
    for k in range(3):
        a=[1]*64
        v=['history']*64
        assert not pick(m,0,0,k,a,v)
        j,l=pairs(m,0,0,k)[0]
        a[j]=2
        assert pick(m,0,0,k,a,v)==dict(full=(j,l))
        v[l]='limit'
        assert pick(m,0,0,k,a,v)==dict(full=(j,l),transition=(j,l))
        a[j]=None
        assert not pick(m,0,0,k,a,v)


def select(m):
    from far_stats import read,ROOT
    from broad_stats import shuffle,masked,ratings
    answers,_,_=read(m)
    lines=shuffle(masked(answers),m)
    a,b=[ratings(lines,Path('review/far')/m,p) for p in ('','second')]
    codes={k:'history' if x==y=='H' else 'limit' if x in 'AD' and y in 'AD' else 'other'
           for k,x,y in zip(lines,a,b,strict=True)}
    stats=Counter()
    picked=[]
    for c,group in enumerate(CLASSES):
        t,rows,_,_=prepare(m,group)
        table={}
        with gzip.open(ROOT/f'{m}.{group}.far.txt.gz','rt') as f:
            next(f)
            for line in f:
                p=json.loads(line)
                if p.get('arm'):
                    for i,w in enumerate(p['winner'],p['offset']):
                        key=i,p['arm']['seed']
                        assert key not in table
                        table[key]=w
        assert len(table)==len(rows)*64
        for i,r in enumerate(rows):
            winners=[table[i,s] for s in SEEDS]
            ok={w:eligible(t,r,w) for w in set(winners)}
            allowed=[w if ok[w] else None for w in winners]
            votes=[codes[answers[group,s][i]] for s in SEEDS]
            stats[group,'ineligible words']+=allowed.count(None)
            for p in range(3):
                banks=pick(m,c,i,p,allowed,votes)
                role='name' if i%2 else 'self'
                if 'full' not in banks:
                    cause='same' if len(set(winners[p::3]))==1 else 'ineligible'
                    stats[group,role,cause]+=1
                if 'transition' not in banks:
                    existing=set(votes[p::3])
                    available={votes[j] for j in range(p,64,3) if allowed[j] is not None}
                    both={'history','limit'}
                    if not both<=existing:cause='missing '+','.join(sorted(both-existing))
                    elif not both<=available:cause='ineligible '+','.join(sorted(both-available))
                    else:cause='same winner'
                    stats[group,role,'no transition',cause]+=1
                for jk in dict.fromkeys(banks.values()):
                    include=[k for k in banks if banks[k]==jk]
                    for k in include:stats[group,role,k]+=1
                    seeds=[SEEDS[j] for j in jk]
                    target=[winners[j] for j in jk]
                    panels(t,r['text'],sorted(target))
                    picked.append(dict(group=group,row=i,panel=p,seeds=seeds,target=target,
                                       banks=include,votes=[votes[j] for j in jk]))
    for k in sorted(stats):print(m,*k,stats[k])
    return picked

if __name__=='__main__':
    for m in sys.argv[2:]:
        if sys.argv[1]=='fixture':fixture(m)
        else:
            assert sys.argv[1]=='freeze' and m in 'HR'
            Path(m+'.unsaid.json').write_text(json.dumps(select(m),separators=(',',':'))+'\n')
