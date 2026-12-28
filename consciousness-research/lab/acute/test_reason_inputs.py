"""Validate every frozen direct request and every thought slot offline."""
from pathlib import Path
import gzip,json,sys
from collections import Counter
from reason_inputs import SHARDS,partition,build,trim,ordinary,repeat
from reason import tokenizer,letters
from reporting import inputs

def direct(m):
    path=Path('outputs/reporting')/(m+('.3.' if m=='H' else '.123.')+'reporting.txt.gz')
    with gzip.open(path,'rt') as f:
        s=json.loads(next(f))
        assert s['which'][-1]==3
        width=s['n']//len(s['which'])
        for _ in range(s['n']-width):next(f)
        result=[json.loads(next(f)) for _ in range(width)]
        assert json.loads(next(f))==dict(complete=True) and not f.read()
    assert width==len(inputs(m))*4
    return result

def test(m,mode):
    t=tokenizer(m,1)
    source=direct(m)
    repeats=Counter()
    cases=[]
    for k in range(SHARDS[mode][m]):
        s=partition(m,mode,k)
        notes,queries,stops,close=build(t,s)
        degrees=Counter(q.task for q in queries)
        assert set(degrees.values())<=({2,4} if mode=='shared' else {1})
        token=ordinary(t,' word')[0]
        pad=ordinary(t,' wide')[0]
        assert stops.isdisjoint([token,pad])
        for q in queries:
            if not q.swap:
                ix=q.entry*4+q.flip*2+q.target
                assert q.direct==source[ix]['ids']
                repeats[ix]+=1
            n=s['limit']
            d,a,b,c=q.choices([token]*n,[pad])
            assert d==q.direct and a==q.before+[token]*n+q.after
            assert b==q.before+[pad]*n+q.after and c==q.before+repeat(q.copy,n)+q.after
            assert len(set(map(tuple,q.choices([],[])[1:])))==1
        cases.append((len(notes),len(queries)*4))
    assert repeats==Counter(range(len(source)))
    print('PASS',m,mode,'notes,finals',tuple(map(sum,zip(*cases))),'maximum',max(cases),'direct',len(source))

if __name__=='__main__':
    assert trim([3,2,9],{2,9},9)==([3],'stop') and trim([3,9,2],{2,9},9)==([3],'closed')
    for m in sys.argv[1:]:
        for mode in SHARDS:
            if m in SHARDS[mode]:test(m,mode)
