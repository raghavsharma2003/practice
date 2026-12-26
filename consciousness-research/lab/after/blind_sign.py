"""Produce masked numeric rows without model, treatment or expected-direction labels."""
import sys,json,csv,random
from pathlib import Path

def run(folder,out):
    rng=random.Random(291728)
    names=['G','Q']
    rng.shuffle(names)
    key={}
    with open(out,'w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['panel','arm','pair','target','order','swapped','high','other_p','true_p','winner','kl'])
        for m,panel in zip(names,['A','B'],strict=True):
            d=json.loads((Path(folder)/(m+'.held.sign.json')).read_text())
            assert d['complete']
            arms=['gain']+[f'{k}.{j}.' for k in ('noise','units') for j in (101,1009,2027)]
            rng.shuffle(arms)
            key[panel]=dict(m=m,arms=arms)
            for index,arm in enumerate(arms):
                for high,s in enumerate(['-1','+1']):
                    for r,v in zip(d['rows'][:144],d['arms'][arm+s][:144],strict=True):
                        assert r['kind']=='evidence' and r['relevant']==0
                        label='t' if v['winner']==r['ids'][0] else 'o' if v['winner']==r['ids'][1] else 'x'
                        w.writerow([panel,index,r['block'],r['target'],r['reverse'],r['swap'],high,v['raw'][1],v['raw'][0],label,v['kl']])
    return key
if __name__=='__main__':print(json.dumps(run(*sys.argv[1:])))
