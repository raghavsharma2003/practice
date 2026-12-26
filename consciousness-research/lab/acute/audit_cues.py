"""Recheck the exact speaker differences independently of the original flat-column assertion."""
from pathlib import Path
import sys,gzip,json
import torch
from model import tokenizer
from frozen import paired_ids

def test():
    z=torch.tensor([[0,1,2,3],[0,2,3,3],[0,1,2,3],[0,1,2,3]])
    pos=torch.tensor([1,1,2,2])
    assert torch.equal(torch.nonzero(z[::2]!=z[1::2])[:,1],pos[::2])
    try:paired_ids(z,pos)
    except AssertionError:pass
    else:raise ValueError('missed a doubly changed pair followed by an identical pair')
    z[1,2]=2
    z[3,2]=4
    paired_ids(z,pos)

def audit(m,name,size):
    t=tokenizer(m,1)
    path=Path('outputs')/name/(m+'.'+name+'.txt.gz')
    with gzip.open(path,'rt') as f:header=json.loads(next(f))
    rows=header['rows']
    for j in range(0,len(rows),size):
        part=rows[j:j+size]
        n=max(r['n'] for r in part)
        ids=torch.tensor([[t.pad_token_id]*(n-r['n'])+t.encode(r['text']) for r in part])
        pos=torch.tensor([n-r['n']+r['role_pos'] for r in part])
        paired_ids(ids,pos)
        for i in range(0,len(part),2):
            a,b=part[i:i+2]
            assert a['text'].split('\n',1)[1]==b['text'].split('\n',1)[1]
            assert a['n']==b['n']
            for x in (i,i+1):
                who=part[x].get('speaker',part[x].get('role'))
                assert t.decode([int(ids[x,pos[x]])]).strip()==who
    print(m,name,len(rows)//2)

if __name__=='__main__':
    test()
    for m in sys.argv[1:]:
        for k,size in [('broad',64),('physical',48),('return',48),('premise',56)]:
            audit(m,k,size)
