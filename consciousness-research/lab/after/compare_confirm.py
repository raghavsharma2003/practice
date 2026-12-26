"""Pristine replay comparison. Compare materials before scores and show all disagreement."""
from pathlib import Path
import json,sys,hashlib,csv
from itertools import zip_longest
import numpy as np
from files import open_log

def compare(a,b,model):
    digests=[hashlib.sha256(),hashlib.sha256()]
    n=hits=0
    worst=kl=0.
    with open_log(a/(model+'.confirm.txt')) as u,open_log(b/(model+'.confirm.txt')) as v:
        for l,r in zip_longest(u,v):
            for line,h in zip([l,r],digests):h.update(line.encode())
            x,y=json.loads(l),json.loads(r)
            assert x.keys()==y.keys()
            if 'rule' not in x:
                for k in x:
                    if k not in ('base','batch_base','teacher_gap'):assert x[k]==y[k],k
            else:
                assert x['rule']==y['rule']
                top=np.array(x['top'])
                n+=top.size
                hits+=int((top!=np.array(y['top'])).sum())
                worst=max(worst,float(abs(np.array(x['p'])-np.array(y['p'])).max()))
                kl=max(kl,float(abs(np.array(x['kl'])-np.array(y['kl'])).max()))
    print(model,'raw SHA256',*(h.hexdigest() for h in digests))
    print('identical',digests[0].digest()==digests[1].digest(),'changed primary winners',hits,'of',n,
          'max probability delta',worst,'max calibration delta',kl)

def diff(a,b):
    def load(folder):
        with (folder/'intervals.csv').open() as f:
            return {(r['model'],r['reference'],r['measure']):float(r['estimate'])
                     for r in csv.DictReader(f) if r['policy']=='single'}
    u,v=load(a),load(b)
    assert u.keys()==v.keys()
    d=max(abs(u[k]-v[k]) for k in u)
    print('Maximum estimate change across primary-policy rows',d)
    assert d<=.01

if __name__=='__main__':
    a,b=map(Path,sys.argv[1:])
    for m in 'HR':compare(a,b,m)
    diff(a,b)
