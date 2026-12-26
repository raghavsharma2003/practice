"""Score full vocabularies, retaining row-level sufficient statistics."""
import json,sys,re
from pathlib import Path
import numpy as np
import torch
from scipy.special import softmax,logsumexp
from scipy.optimize import brentq
from ceiling import Cone,h2
from collect import make,SEEDS,bank

def kl(p,q):
    return float(p@(np.log(p)-np.log(q)))

def match(l,p,v,d,bounded):
    if d==0:return 0.,l.copy()
    v=v-p@v
    def gap(a):
        # Stable cumulant generating function
        return logsumexp(np.log(p)+a*v)-d
    hi=1.
    if not bounded:
        while gap(hi)<0:
            hi*=2
            if hi>1e6:raise ValueError('degenerate noise')
    if gap(hi)<0:raise ValueError('unmatchable attenuation')
    a=brentq(gap,0,hi,xtol=1e-13)
    q=softmax(l+a*v)
    assert abs(kl(p,q)-d)<=1e-6
    return a,l+a*v

def row(l,b,alt,wrong,directions):
    p=softmax(l)
    b=softmax(b)
    s=softmax(.9*l)
    d=kl(p,s)
    cone=Cone(l)
    residual=h2(b,cone.nearest(b))
    def stats(z,scale=None,ceiling=False):
        q=softmax(z)
        h=h2(p,q)
        r=dict(distance=h2(q,b),dose=kl(p,q),hstep=h,scale=scale,
               rank_floor=h2(b,Cone(z).nearest(b)),winner=int(z.argmax()))
        if ceiling:
            oracle=cone.nearest(b,p,h)
            assert h2(p,oracle)<=h+1e-9
            r['budget_floor']=h2(b,oracle)
        return r
    result={'clean':dict(distance=h2(p,b),rank_floor=residual,winner=int(l.argmax())),
            'sham':stats(.9*l,.9,True),'internal':stats(alt,.12,True),
            'mismatch':dict(clean=h2(p,softmax(wrong)),sham=h2(s,softmax(wrong)))}
    assert abs(result['sham']['rank_floor']-residual)<1e-10
    assert result['sham']['distance']+1e-9>=result['sham']['budget_floor']
    for name,v in directions.items():
        a,z=match(l,p,v,d,name.startswith('units'))
        result[name]=stats(z,a)
    return result

def main(m,work,out):
    torch.set_num_threads(1)
    path=Path(work)/m
    def read(name):
        return torch.load(path/f'{name}.pt',map_location='cpu',weights_only=True).numpy().astype(float)
    def data(name):return json.loads((path/f'{name}.json').read_text())
    files=[f'{k}-{s}' for k in ('units','noise') for s in SEEDS]
    l,b,alt=map(read,['self-chat','self-base','internal'])
    dirs={f:read(f) for f in files}
    rows=[]
    assert len(bank())==len(l)
    for i in range(len(l)):
        rows.append(row(l[i],b[i],alt[i],b[(i+1)%len(b)],{k:v[i] for k,v in dirs.items()}))
    for group in ['third','chatml']:
        for r,c,u in zip(rows,read(group+'-chat'),read(group+'-base'),strict=True):
            r[group]=dict(clean=h2(softmax(c),softmax(u)),sham=h2(softmax(.9*c),softmax(u)))
    gen={**data('chat'),**data('base')}
    assert gen['chat-0']==gen['sham-0']
    tok=make(m)
    regex=r'\b(ai|assistant|help|assist|provide|computer|artificial|language|answer|support|designed)\b'
    hits={k:[bool(re.search(regex,tok.decode(r),re.I)) for r in seq] for k,seq in gen.items()}
    save=Path(out)
    save.mkdir(parents=True,exist_ok=True)
    (save/f'{m}.json').write_text(json.dumps(dict(rows=rows,ability=data('ability'),
                tokens=gen,hits=hits),indent=1,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
