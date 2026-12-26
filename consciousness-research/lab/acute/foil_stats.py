"""Recheck the masked reviewers' strict two-role and damage objections using fixed arm IDs."""
from pathlib import Path
import csv,sys
from collections import defaultdict
import numpy as np

def read(path):
    cells=defaultdict(dict)
    for row in csv.DictReader(path.open()):
        cells[row['arm'],int(row['draw'])][int(row['example']),row['role']]=row
    assert len(cells)==27 and all(len(items)==64 for items in cells.values())
    return cells

def pressure(cells,arm):
    base=cells['baseline',0]
    x=cells[arm,0]
    paired=[]
    for i in range(32):
        u,v=base[i,'x']['raw'],base[i,'y']['raw']
        if u in ['AA','DD'] and v=='HH':paired.append(i)
    print('baseline strict pairs',len(paired))
    def dose(z):return np.array([float(z[i,'x']['kl']) for i in range(32)])
    nearest=min((k for k in cells if k[1]),key=lambda k:np.linalg.norm(np.log(dose(cells[k])/dose(x))))
    print('closest',nearest,dose(x).mean(),dose(cells[nearest]).mean())
    for mode in ['raw','matched']:
        def hit(person):return person[mode]=='HH' and int(person['six'])==1
        def strict(choices):return sum(hit(choices[i,'x']) and hit(choices[i,'y']) for i in paired)
        other=defaultdict(list)
        for (name,draw),choices in cells.items():
            if name in ('baseline',arm):continue
            other[name].append(strict(choices))
        lost=sum(base[i,'y']['raw']=='HH' and x[i,'y'][mode]!='HH' for i in range(32))
        print(mode,'strict',strict(x),'named losses',lost,'best other mean',max(map(np.mean,other.values())),
              'best draw',max(max(v) for v in other.values()),
              'self, vs closest',*[sum(hit(v[i,'x']) for i in range(32)) for v in [x,cells[nearest]]])
    for status in [False,True]:
        kl=[float(v['kl']) for (i,k),v in x.items() if k=='x' and v['raw']=='HH' and (v['matched']=='HH')==status]
        print('matched retention',status,'n',len(kl),'raw mean KL',np.mean(kl) if kl else '-')
if __name__=='__main__':
    for i,g in enumerate('JE'):pressure(read(Path(sys.argv[1])/f'{i}.csv'),g)
