"""Exercise every packet boundary with synthetic arrays. Models and vocabularies unused."""
from unittest.mock import patch
import tempfile,torch,gzip,shutil
from pathlib import Path
import transitions
from event_stats import compare

def sample(model,m,b,*args,**kwargs):return torch.randn(len(b['input_ids']),72)
def inputs(m,rows,device):return None,dict(input_ids=torch.zeros(len(rows),5,dtype=torch.long)),[True]*len(rows)

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        with patch.multiple(transitions,load=lambda *a:None,run=sample,inputs=inputs,validate=lambda *a:None):
            transitions.matrix('H',root,'cpu')
        with (root/'H.events.txt').open('rb') as f,gzip.open(root/'H.events.txt.gz','wb') as g:shutil.copyfileobj(f,g)
        x=list(compare(root,'H'))
        assert len(x)==54
        assert not any(r['merit']>=.005 for r in x)
        print('PASS synthetic arrays')
