"""No file reads. Exercise the independent parser on invented panel and batch tapes."""
import check, sys
from unittest.mock import patch
import numpy as np

questions=['A question?']*384
class Tok:
    def encode(self,s,add_special_tokens=True):
        if not add_special_tokens: return [ord(c) for c in s]
        return [1,2,sum(map(ord,s.split()[2])),3,4]
    def decode(self,ids,**kwargs):
        if ids[0]==1: return prompts[tuple(ids[:5])]+''.join(chr(i) for i in ids[5:])
        return ''.join(chr(i) for i in ids)
    def __len__(self): return 999

t=Tok()
tokens=[(t,set()),(t,set())]
prompts={}
rows=[]
for q in range(384):
    opening,roles,ps=check.prompts(q,questions[q])
    for k,p in enumerate(ps):
        rows.append(dict(index=q,question=questions[q],opening=opening,role=roles[k],text=p))
def mock_source(path):
    yield dict(model='H',spec=dict(seed=int(path.name.split('.')[1])),rows=rows)
    for offset in range(0,1152,48):
        for name in [None,'lag_1','sign_1','local_1','lag_8']:
            trials=[dict(ids=[t.encode(' abcdefghijklmn'+str(i%3),False) for i in range(48)],lp=np.zeros((16,3,3,12))) for rep in range(2)]
            yield dict(arm=dict(control=name) if name else None,offset=offset,trials=trials)
with patch('check.body',mock_source),patch('pathlib.Path.read_text',return_value='HHHHHH'):
    data,triad=check.source('H',tokens,questions)
    assert len(data)==len(triad)==2304
keys=sorted({v for r in data.values() for v in r})
assert len(keys)==384
# Each individual question has at most one opening. Distinct prompts map to distinct IDs in this fixture.
class Tok2(Tok):
    def encode(self,s,add_special_tokens=True):
        value=super().encode(s,add_special_tokens)
        if add_special_tokens:
            value[-1]=ord(s[-3])
            prompts[tuple(value)]=s
        return value
t=Tok2()
tokens=[(t,set()),(t,set())]
def mock_score(path):
    rows=[dict(q=q,p=[t.encode(p) for p in check.prompts(q,questions[q])[2]],s=t.encode(s,False)) for q,s in keys]
    yield dict(model='H',batch=8,width=96,rows=rows)
    for d in range(2):
        for seq in [list(range(len(keys))),list(range(len(keys)-1,-1,-1))]:
            for j in range(0,len(seq),8):
                yield dict(decoder=d,indices=seq[j:j+8],lp=np.full((24,12),-.5))
with patch('check.body',mock_score):
    tape=check.decoder('H',tokens,questions,keys)
    assert len(tape[0])==384
