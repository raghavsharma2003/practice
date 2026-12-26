"""Exercise every scale, estimate and cross-check path using fake logits."""
import tempfile,shutil,gzip
from pathlib import Path
from unittest.mock import patch
import json,torch
import reflection
from reflect_stats import read,estimates

def synthetic(a,m,b,*args,**kwargs):
    return torch.randn(len(b['input_ids']),96)
def inputs(m,rows,d):
    return None,dict(input_ids=torch.zeros(len(rows),12,dtype=torch.long)),[True]*len(rows)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        lock=Path('ROLLOUT.json')
        with patch.multiple(reflection,inputs=inputs,run=synthetic,load=lambda *args:None):
            reflection.collect('R',json.loads(lock.read_text())['R'],path,'cpu',208)
        with (path/'R.reflect.txt').open('rb') as f,gzip.open(path/'R.reflect.txt.gz','wb') as g:
            shutil.copyfileobj(f,g)
        x=list(estimates(*read(path,'R',lock,False)))
        assert len(x)==132
        print('PASS synthetic propagation analysis')
