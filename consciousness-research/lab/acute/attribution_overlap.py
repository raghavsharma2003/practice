"""Do matching counts arise from matching cases? Secondary paired descriptions only."""
from pathlib import Path
import sys
import numpy as np
from relay_stats import pack,masked,shuffle,ratings,split,write

def analyze(m):
    rows,txt,first=pack(m)
    ix,_=split(rows,m)
    names=shuffle(masked(dict(all=txt.ravel().tolist())),m)
    d=Path('review/relay')/m
    x,y=[ratings(names,d,p) for p in ('','second')]
    codes=dict(zip(names,(x=='H')&(y=='H'),strict=True))
    h=np.array([codes[v] for v in txt.ravel()]).reshape(txt.shape)
    cases=[]
    for u,v in [('youF','nameF'),('youC','nameC'),('F','youF'),('F','nameF')]:
        i,j=ix[u],ix[v]
        for a,b in zip(i,j,strict=True):
            assert rows[a]['bank']==rows[b]['bank'] and rows[a]['reply']==rows[b]['reply']
        for step in range(8):
            l=h[:,i,step]
            r=h[:,j,step]
            cases.append(dict(model=m,left=u,right=v,hop=step+1,n=l.size,both=int((l&r).sum()),
                left_only=int((l&~r).sum()),right_only=int((~l&r).sum()),neither=int((~l&~r).sum()),
                same_text=int((txt[:,i,step]==txt[:,j,step]).sum()),
                same_first=int((first[:,i,step]==first[:,j,step]).sum())))
    for c in cases:
        assert c['both']+c['left_only']+c['right_only']+c['neither']==c['n']
        if c['hop']==1:print(c)
    write(cases,Path(f'outputs/{m}.attribution_overlap.csv'))

if __name__=='__main__':analyze(sys.argv[1])
