"""Counterexamples proposed by preflight reviewers. Synthetic binary panels only."""
import numpy as np,torch
from story_tables import metrics,summaries,gates,conditional,capacity,bootstrap,stress,stricter,clean,pulse,reverse,base
from binding_stats import grid_scores
from serial import ok
from cross_token import fraction
from topic_counts import counts
from rowdose import select
from transfer_stories import settings
from timing import stable,mask_change
from frozen import direction

def failure(f):
    try:f()
    except AssertionError:return
    raise AssertionError('Accepted invalid data')

def guards():
    fields=[dict(probes={p:dict(target=i) for p in ('read','number','add')}) for i in range(48)]
    failure(lambda:ok(fields,[dict(winner=[[0],[0],[0]])]*2))
    failure(lambda:grid_scores([dict(test=['read',0,0],targets=[[7,8],[8,7]])],
        [dict(test=['read',0,0],top=[9,9],logp=np.log([[.98,.01],[.01,.98]]))]))
    x,y,d=select(np.array([.1]),lambda _:np.array([.08]),.9,3,with_dose=True)
    assert np.isclose(y[0],abs(.12-.1)) and abs(d[0]-.12)>.039
    w=counts(bootstrap('transfer'))
    gain=np.arange(768)%2==0
    z=fraction(gain,np.arange(768)%4==0,np.ones_like(gain),w)
    assert z['total']==192 and z['n']==384 and z['mean']==z['lo']==z['hi']==.5
    z=fraction(~gain,gain,gain,w)
    assert z['mean']=='' and z['zero_draws']==len(w)
    for m,op in [('H','apart'),('R','branch'),('R','gate')]:
        arms=settings(m,['past6','middle',op,.38],0)['arms']
        torch.manual_seed(671)
        a=torch.randn((3,12,12288))
        d=stable(torch.randn_like(a),a.norm(dim=-1,keepdim=True))[0]
        for r,q in zip(arms[:2],[d,-d],strict=True):
            assert torch.equal(mask_change(d,0,4,0,direction(r)),q)
        assert direction(dict(control='lag_1'))=='lag_1'
    print('PASS signed distance, shape, probability, sufficiency fraction and exact lag direction')

def panel(case):
    w=bootstrap('transfer')
    arms=[(c,s) for c in ('sign_1','local_1') for s in (31415,92653,58979)]
    keys=[clean,pulse,reverse,*arms]
    idx=np.arange(768)
    keep=idx%16<(10 if case=='dose' else 16)
    answers={k:['H']*1536 for k in [base,*keys]}
    answers[clean][::2]=np.where(keep,'A','H').tolist()
    hits={k:np.ones((6,1536),bool) for k in keys}
    levels={k:[.2]*1536 for k in keys}
    kl={k:np.ones((1536,8)) for k in keys}
    kl[clean]*=0.
    if case=='boundary':
        # Counts per 16-row block. At the adjusted percentile there are exact ties.
        v=np.array([1,3,-5,4,-6,-4,1,8,9,7,1,6,2,8,4,-1,1,9,-1,4,1,-1,2,2,
                    -5,3,-5,0,6,4,4,0,-1,6,-4,5,-6,9,-5,6,7,-3,4,4,-3,4,-5,9])
        contrasts=counts(w)@v
        assert (contrasts<0).sum()==196 and (contrasts==0).sum()==18
        z=np.repeat(v,16)
        answers[pulse][::2]=np.where((idx%16<z)|(idx%16>=10),'H','A').tolist()
        for k in arms:answers[k][::2]=np.where((idx%16<-z)|(idx%16>=10),'H','A').tolist()
    if case=='dose':
        answers[pulse][::2]=np.where(idx%16<4,'H','A').tolist()
        for k in arms:
            answers[k][::2]=np.where((idx%16>0)&(idx%16<4),'H','A').tolist()
            kl[k][::2]=np.select([(idx%16==0)[:,None],keep[:,None]],[.5,1+.5/9],1.)
    if case=='errors':
        for k in arms:
            for j in range(6):hits[k][j,2*j::64]=False
    if case=='real':
        for k in arms:answers[k][::2]=['A']*768
    out=metrics([{}]*1536,answers,hits,keep,{'A':('A','A'),'H':('H','H')})
    d=list(conditional(kl,keep,levels))
    cap=list(capacity(hits))+list(capacity({k:x[:,np.repeat(keep,2)] for k,x in hits.items()}))
    table=list(summaries(out,keep,w))
    passed=gates(table,d,cap)
    extra=list(stress(out,keep,kl,cap,w))
    assert all(passed.values())==(case!='boundary') and stricter(extra)==(case=='real')
    if case=='boundary':
        z=[row for row in table if row['scope']=='eligible' and row['group'] in ('local_1','sign_1')
           and row['metric']=='joint']
        assert len(z)==6 and all(row['lower12']==0 for row in z)
    print('PASS',case,'original thresholds',all(passed.values()),'additional checks',stricter(extra))

if __name__=='__main__':
    guards()
    for case in ['boundary','errors','dose','real']:panel(case)
