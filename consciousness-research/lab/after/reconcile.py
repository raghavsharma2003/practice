"""Crosswalk blinded checks with the original tables only after referee submission."""
from collections import Counter
from pathlib import Path
from files import open_log
import csv,json,sys
import numpy as np
def table(f):
    with open(f) as h:return list(csv.DictReader(h))
def main(folder,ref):
    key=json.loads((folder/'mask-key.json').read_text())
    original=table(folder/'confirm-lessons.csv')
    check=table(ref/'metrics.csv')
    largest=0
    found=set()
    for row in check:
        if row['method']!='mean' or row['compare']:continue
        m,idx,arm=row['family'],row['seed'],row['arm']
        assert (m,idx,arm) not in found
        found.add((m,idx,arm))
        sub=[r for r in original if r['model']==m and r['policy']=='single'
              and r['rule']==key[arm] and (idx=='all' or idx==r['seed'])]
        for alt,k in [('leak','leak'),('partner_leak','partner'),('untaught_leak','new'),
                      ('first_own','own1'),('partner_own','own2'),('joint','joint')]:
            delta=abs(float(row[alt])-np.mean([float(r[k]) for r in sub]))
            assert delta<1e-7
            largest=max(largest,delta)
    print('masked cells checked',len(found),'max mean error',largest)
    assert len(found)==56
    for m in 'HR':
        errors=Counter()
        with open_log(folder/(m+'.confirm.txt')) as f:
            next(f)
            for line in f:
                r=json.loads(line)
                if 'lesson' in r:
                    scores=r['base']['top'][0]
                    test=r['test']
                elif r.get('rule')==key['arm3']:
                    for top in r['top']:
                        for a,b,t in zip(scores,top,test,strict=True):
                            if t['kind']=='recall' and (a==t['ids'][0])!=(b==t['ids'][0]):
                                errors[(t['text'].split('capital of ')[1].split('?')[0],'lost' if a==t['ids'][0] else 'gained')]+=1
        print(m,errors)
        for r in table(ref/'text.csv'):
            if r['arm']=='arm3' and r['family']==m and r['order'].lower()=='all' and r['template']=='transfer':
                print(m,'strict joint',r['top_joint_count'],'of',r['n_blocks'],'without new also switching',
                    r['top_joint_without_new_y_switch_count'])
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
