"""Reject incomplete or duplicated development arms before pairing by lesson."""
import hashlib,json,sys
from collections import Counter
from itertools import product
from pathlib import Path
import numpy as np
from learning import DEVS,SITES,RULES
from record import sample,WORLDS

def validate(files,models,seeds=DEVS,sites=SITES,rules=RULES):
    manifest=set(product(models,seeds,sites,rules))
    assert len(files)==len(models)
    sources={}
    for file in files:
        with file.open() as stream:
            meta=json.loads(next(stream))
            m=meta['model']
            assert m in models and m not in sources
            sources[m]=hashlib.sha256(file.read_bytes()).hexdigest()
            content={}
            for seed,site in product(seeds,sites):
                header=json.loads(next(stream))
                spec=json.loads(json.dumps(sample(seed,0)))
                assert header['lesson']==spec
                assert content.setdefault(seed,header)==header
                teach=json.loads(next(stream))
                assert teach['config']==list(site)
                assert teach['worlds']==[list(w) for w in WORLDS]
                assert len(teach['teacher_gap'])==len(header['train'])
                assert np.isfinite(teach['teacher_gap']).all()
                for r in rules:
                    data=json.loads(next(stream))
                    assert data['rule']==r
                    manifest.remove((m,seed,site,r))
                    for k in ('kl','alpha','norm','audit'):
                        x=np.array(data[k])
                        assert x.shape==(4,) and np.isfinite(x).all() and (x>0).all()
                    path=np.array(data['path'])
                    assert path.shape[1:]==(2,4)
                    assert np.isfinite(path).all()
                    assert ((path[:,0]==data['norm'])&(np.abs(path[:,1]-data['kl'])<1e-7)).any(0).all()
                    assert np.array(data['p']).shape==(4,len(header['test']),2)
                    assert np.array(data['top']).shape==(4,len(header['test']))
            assert json.loads(next(stream))=={'complete':True}
            assert not stream.read().strip()
    assert not manifest
    return sources

if __name__=='__main__':
    files=sorted(Path(sys.argv[1]).glob('*.development.txt'))
    print(validate(files,sys.argv[2] if len(sys.argv)>2 else 'HR'))
