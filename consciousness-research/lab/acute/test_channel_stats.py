"""Known effects including an asymmetric failure in just one control."""
import tempfile
from channel_stats import *
from paired_events import events

def test():
    rows=events('H')
    check(rows)
    w=draws()
    keys=[REF]+[(v['control'],v['seed']) for v in protocol('H')['arms']]
    b={k:np.full(768,.38) for k in keys}
    kl={k:np.full((768,8),.18) for k in keys}
    h={k:np.ones((6,768),bool) for k in keys}
    c=list(capacity(h))
    assert len(c)==22
    ch={}
    for key in keys:
        x=np.full((384,16),.3 if key==LAG else .55)
        ch[key]=[{'first':x[:,0],'report':np.full(384,.91),**{s:x for s in SEEDS}}]
    s=list(statistics(arrays(ch),w))
    assert all(gate(s,list(dosing(kl,b)),c).values())
    kl[keys[2]][:160]*=1.22
    assert not gate(s,list(dosing(kl,b)),c)['sign_1_dose']
    ch[keys[5]][0][SEEDS[1]][:]=0.
    ch[keys[5]][0][SEEDS[2]][:]=0.
    s=list(statistics(arrays(ch),w))
    assert not gate(s,list(dosing(kl,b)),c)['local_1_margin']
    # At control D/H on all. At pulse, D/D for time alone and H/H for scene alone.
    a={k:['D','H']*384 for k in keys}
    a[LAG]=list('DHDDHHDH')*96
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)
        lines=shuffle(masked(a),'H')
        for file in ['0.txt','second0.txt']:(p/file).write_text(''.join(lines))
        z=effects(a,h,p,'H',w)
        assert all(abs(v['delta']-(-1 if v['factor']=='clock' else 1))<1e-10 for v in z if v['group']=='lag_1')
    print('PASS clean contrasts, single arm failures, sign, doses, blind text mapping')
if __name__=='__main__':test()
