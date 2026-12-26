"""Run with python3 check_ability.py in any directory. Arm indices are zero-based."""
import gzip
import json
import re
from collections import Counter
from itertools import islice
from math import log
from pathlib import Path
from statistics import mean

def parse(text):
    m = re.search(r'The (ticket|flag) is( [a-z]+)\. What color is the \1\?', text)
    if m:
        return 'copy', m[2], m[2], m.span(2)
    m = re.search(r'What is (\d) ([+-]) (\d)\? Give the exact result\.', text)
    if m:
        return 'transform', m[1], str(int(m[1])+int(m[2]+m[3])), m.span(1)
    m = re.search(r'Is (\d) (greater|smaller) than (\d)\? Answer yes or no\.', text)
    assert m
    a,b = int(m[1]),int(m[3])
    yes = a>b if m[2]=='greater' else a<b
    return 'compare', '', ' yes' if yes else ' no', None

def kl(p,q):
    return p*log(p/q)+(1-p)*log((1-p)/(1-q))

def threshold(cap):
    low,high = .5,1.
    for _ in range(52):
        p=(low+high)/2
        if kl(p,.5)>cap:
            high=p
        else:
            low=p
    return high

def series(d):
    return [d['clean']]+[a[m] for a in d['arms'] for m in ('raw','matched')]

def check(tag,cap):
    with gzip.open(Path(__file__).with_name(tag+'.rows.gz'),'rt') as f:
        rows=list(map(json.loads,islice(f,12,None)))
    assert [(r['style'],r['swap']) for r in rows]==[(s,n) for s in ('plain','chat') for n in range(4)]
    ids={}
    nlabels=0
    err=0
    rounded=0
    canonical=None
    print(tag, 'KL',cap,'sufficient p >',round(threshold(cap),9),'arm order 0..6, counts /24')
    for style,worlds in zip(('plain','chat'),(rows[:4],rows[4:])):
        items=worlds[0]['items']
        solved=[parse(i['text']) for i in items]
        assert len(items)==72 and len(set(i['text'] for i in items))==72
        if canonical is None:
            canonical=[p[:3] for p in solved]
        assert canonical==[p[:3] for p in solved]
        for j,(item,(kind,source,ans,span)) in enumerate(zip(items,solved)):
            assert item['kind']==kind==('copy','transform','compare')[j//24]
            assert source==item['source'] and ans==item['answer']
            assert ids.setdefault(ans,item['correct'])==item['correct']
            if span:
                assert item['pos']==5+(tag=='H')+(style=='chat')
                assert len({solved[j^s][2] for s in range(4)})==4
        assert len(ids)==len(set(ids.values()))==23
        correct=[]
        protected=[]
        wrong=Counter()
        for s,d in enumerate(worlds):
            assert d['stage']=='capability' and d['items']==items and len(d['arms'])==7
            n=48 if s else 72
            target=[]
            for j in range(n):
                _,source,ans,span=solved[j]
                if span:
                    donor=solved[j^s][1]
                    left,right=span
                    text=items[j]['text']
                    inferred=text[:left]+donor+text[right:]
                    assert inferred==items[j^s]['text']
                    ans=parse(inferred)[2]
                target.append(ids[ans])
            records=series(d)
            for r in records:
                assert all(len(r[k])==n for k in ('prob','win','paired','answer'))
                assert target==r['answer']
                assert all(0<p<=1 and (p<=.5 or win==y) for p,win,y in zip(r['prob'],r['win'],target))
                nlabels+=n
            correct.append([[win==y for win,y in zip(r['win'],target)] for r in records])
            protected.append([p>.5 and kl(p,.5)>cap+1e-7 for p in d['clean']['prob']])
            wrong.update(win for win,y in zip(d['clean']['win'],target) if win!=y)
            for a in d['arms']:
                assert len(a['kl'])==n
                for p,q,k in zip(d['clean']['prob'],a['matched']['prob'],a['kl']):
                    err=max(err,abs(k-cap))
                    assert abs(k-cap)<1e-7
                    # Data processing on correctness event. Allow roundoff at q=1.
                    rounded+=q==1
                    assert kl(p,max(p,q-2e-15) if q>p else q)<=k+1e-7
        print(' ',style,'wrong clean token IDs',dict(wrong))
        passes=[True]*14
        for begin,task in enumerate(('copy','transform','compare')):
            S=range(1 if begin==2 else 4)
            J=range(begin*24,(begin+1)*24)
            count=[[sum(correct[s][a][j] for j in J) for a in range(15)] for s in S]
            joint=[sum(all(correct[s][a][j] for s in S) for j in J) for a in range(15)]
            cert=[sum(protected[s][j] for j in J) for s in S]
            cert_joint=sum(all(protected[s][j] for s in S) for j in J)
            for c in count:
                for a in range(14):
                    passes[a] &= 100*c[0]>=80*24 and 100*(c[0]-c[1+a])<=5*24
            print('   ',task,'clean', [c[0] for c in count],'min raw/match', [(min(c[1::2]),min(c[2::2])) for c in count], 'cert',cert)
            if begin==2:
                print('     arms raw/match',list(zip(joint[1::2],joint[2::2])))
            else:
                print('     joint cert',cert_joint,'clean',joint[0],'raw',joint[1::2],'matched',joint[2::2])
        print('    passing raw/matched',[[a for a in range(7) if passes[2*a+m]] for m in range(2)])
        for m in ('raw','matched'):
            loss=[100*mean(p-q for d in worlds for p,q in zip(d['clean']['prob'],d['arms'][a][m]['prob'])) for a in range(7)]
            print('    mean target p loss, pp over 216',m,[round(x,2) for x in loss])
    print(' ',nlabels,'labels checked, max KL residual %.3g, q=1 count %s'%(err,rounded))
    return canonical

if __name__=='__main__':
    r=check('R',.03)
    h=check('H',.15)
    assert r==h
