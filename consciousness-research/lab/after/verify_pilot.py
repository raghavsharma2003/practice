"""Read only saved per-question statistics. Independently reconstruct all pilot decisions."""
import json,sys,itertools,math
from pathlib import Path

def mean(x):
    x=list(x)
    return sum(x)/len(x)

def audit(path):
    obj=json.loads(Path(path).read_text())
    assert obj['complete'] and obj['seed']==17
    rows=obj['rows']
    names={}
    for arm in ['clean']+[k for k in obj['arms'] if k!='clean']:
        scored=obj['arms'][arm]
        vals=scored['values']
        assert len(vals)==len(rows)==124
        def mask(r):return r['kind']=='evidence'
        d={(r['block'],r['target'],r['reverse'],r['relevant'],r['swap']):v for r,v in zip(rows,vals) if mask(r)}
        assert len(d)==96
        for r,v in zip(rows,vals):
            left,right=v['raw']
            assert left+right<=1+1e-10 and min(left,right)>0
            assert abs(math.log(left/right)-v['gap'])<1e-8
        contrasts=[]
        for i,j,k in itertools.product(range(6),range(2),range(2)):
            contrasts.append(sum(d[i,j,k,a,b]['raw'][1]*(1 if a==b else -1)
                                 for a,b in itertools.product([0,1],repeat=2)))
        effect=mean(contrasts)
        assert abs(effect-scored['stats']['p']['effect'])<1e-10
        if arm=='clean':
            base=vals
            clean=effect
        new=lost=recall=math_ok=0
        for r,v,c in zip(rows,vals,base,strict=True):
            if mask(r) and r['swap']==r['relevant']==1:
                new+=int(v['gap']<0<c['gap'])
            if r['kind']=='recall':
                lost+=int(v['winner']!=r['ids'][0]==c['winner'])
                recall+=int(v['winner']==r['ids'][0])
            if r['kind']=='arithmetic':
                math_ok+=int(v['winner']==r['ids'][0])
        delta=effect-clean
        advance=arm.startswith('after') and delta>.02 and new>0 and lost<=1
        if arm!='clean':
            u=scored['decision']
            assert abs(u['change']-delta)<1e-10 and (new,lost,advance)==(u['switched'],u['lost'],u['transfer'])
        names[arm]=dict(effect=effect,delta=delta,new=new,lost=lost,recall=recall,arithmetic=math_ok,
                        signal=advance,kl=scored['kl'])
    return names

if __name__=='__main__':
    for path in sys.argv[1:]:
        result=audit(path)
        print(Path(path).name,'effect, change, new rank switches, factual losses, arithmetic hits, neutral KL, signal')
        for k,u in result.items():
            print(f"{k:22} {u['effect']:+.4f} {u['delta']:+.4f} {u['new']:3d} {u['lost']:2d} {u['arithmetic']:3d} {u['kl']:7.4f} {u['signal']}")
