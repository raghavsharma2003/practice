"""Post hoc on SIGN, prospective on the separately scheduled wording checks."""
from pathlib import Path
import json,sys,numpy as np

def decompose(v,rows):
    # Query always held fixed. Four combinations: which country and which city came last?
    out={}
    for x,r in zip(v,rows,strict=True):
        last=2*(r['target']^r['reverse'])-1
        other=last*(2*r['swap']-1)
        # Other city is last iff target is last and swapped, or target first and aligned.
        key=r['block'],r['target']
        d=out.setdefault(key,{})
        assert (last,other) not in d
        d[last,other]=-x['gap']
    z=[]
    for k,d in sorted(out.items()):
        assert len(d)==4
        vals=np.array([[1,c,l,c*l] for c,l in d])
        coef=vals.T@np.array(list(d.values()))/4
        np.testing.assert_allclose(vals@coef,list(d.values()),atol=1.e-10)
        z.append(coef)
    return np.array(z).reshape(-1,2,4).mean(1)

def test(rows,arms,high,low):
    x,y=[decompose(arms[k][:144],rows[:144]) for k in (high,low)]
    return 2*(x-y)

def describe(x):
    idx=np.random.default_rng(97931).integers(18,size=(50000,18))
    lo,hi=np.quantile(x[idx].mean(1),[.025,.975],axis=0)
    return ' '.join(f'{v:+.4f} [{a:+.4f},{b:+.4f}]' for v,a,b in zip(x.mean(0),lo,hi))

if __name__=='__main__':
    for f in sys.argv[1:]:
        d=json.loads(Path(f).read_text())
        print(Path(f).name,'2×offset / country position / city position / binding (log odds)')
        if 'seeds' in d:
            primary=test(d['rows'],d['arms'],'gain+1','gain-1')
            print('gain',describe(primary))
            for k in ('noise','units'):
                for s in d['seeds']:
                    prefix=f'{k}.{s}.'
                    control=test(d['rows'],d['arms'],prefix+'+1',prefix+'-1')
                    print('gain minus',k,s,describe(primary-control))
        else:
            for k in sorted(d):
                print(k,describe(test(d[k]['rows'],d[k]['arms'],'1','-1')))
