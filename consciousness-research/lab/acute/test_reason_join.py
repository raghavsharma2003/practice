"""Stress the frozen pair join on the original direct answers. No new model output."""
import csv
from fractions import Fraction as F
from reason_stats import cells,tabulate,bank,inputs,direct,letters,tokenizer
from reason_decide import tab
from reason_inputs import ARMS
from topic_counts import counts
from analyze import bootstrap
import sys

def test(m):
    # Substitute the real four original direct responses into every arm. For a
    # swapped prompt select the target corresponding to the same instruction.
    t=tokenizer(m,1)
    opts=letters(t)
    quality={}
    examples=bank(m,quality=quality)
    base=direct(m)
    draws=counts(bootstrap('transfer'))
    with open(f'outputs/reporting/{m}.contrasts.csv') as f:
        refs={(int(r['index']),int(r['pair'])):int(r['z']) for r in csv.DictReader(f)}
    for mode in (('native','shared') if m=='R' else ('shared',)):
        lookup={}
        for i,_ in enumerate(inputs(m)):
            for p,j,k in cells(mode):
                x=base[4*i+2*j+(k^p)]
                a,b,_=x['z']
                w=x['best']
                letter=int(w==opts[0])-int(w==opts[1])
                for arm in ARMS:
                    lookup[i,p,j,k,arm]=dict(letter=letter,diff=F(a)-F(b),
                                            mass=1.,tokens=1,end='closed')
        rows=list(tabulate(m,mode,lookup,examples,quality))
        for r in rows:
            if r['marked']:continue
            d=refs[r['index'],r['pair']]
            for key in ('pooled','pooled0'):
                assert r[key]==(1 if d>0 else .5 if d==0 else 0)
        summary,tests=tab(rows,m,mode,draws)
        for row in tests:
            if row['reference']!='observer':
                assert all(row[k]==0 for k in ('mean','lower','upper'))
        n=sum(not r['marked'] and r['pair']!=2 and r['stable'] and r['arm']=='direct' for r in rows)
        print('PASS',m,mode,len(rows),'joined, stable self pairs',n,flush=True)

if __name__=='__main__':
    for model in sys.argv[1:]:test(model)
