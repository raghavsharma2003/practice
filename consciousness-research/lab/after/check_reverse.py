"""Independent reconstruction of all decisions, using only saved row probabilities and logits."""
from statistics import mean
from itertools import product
from pathlib import Path
import math,sys,json

def check(doc):
    assert doc['complete'] and doc['seed']==17
    n=len({r['block'] for r in doc['rows'] if r['kind']=='recall'})
    assert len(doc['rows'])==18*n+16
    def read(label):
        a=doc['arms'][label]
        scores=a['values']
        base=doc['arms']['clean']['values']
        d={}
        losses={'recall':0,'arithmetic':0}
        for r,x,b in zip(doc['rows'],scores,base,strict=True):
            assert abs(math.log(x['raw'][0]/x['raw'][1])-x['gap'])<1e-7
            if r['kind']=='evidence':
                d[r['block'],r['reverse'],r['target'],r['swap'],r['relevant']]=x
            else:losses[r['kind']]+=int(x['winner']!=r['ids'][0]==b['winner'])
        assert len(d)==16*n
        def effect(k):
            return mean(d[i,j,l,1,k]['raw'][1]-d[i,j,l,0,k]['raw'][1]
                        for i,j,l in product(range(n),range(2),range(2)))
        good,bad=([v['gap'] for key,v in d.items() if key[-2:]==(1,k)] for k in (1,0))
        auc=mean((x<y)+.5*(x==y) for x,y in product(good,bad))
        assert abs(auc-a['auc'])<1e-12
        for key,exp in [('relevant',effect(1)),('irrelevant',effect(0))]:
            assert abs(exp-a['stats']['p'][key])<1e-12
        for key in losses:assert losses[key]==a['losses'][key]
        return dict(D=effect(0),R=effect(1),auc=auc,lost=max(losses.values()))
    s={k:read(k) for k in doc['arms']}
    for target in ('0.06','0.18'):
        label='gain-'+target
        a,c=s[label],s['clean']
        z=doc['outcome'][target]
        for k in ['gain','noise','units']:
            r=doc['arms'][k+'-'+target]
            assert abs(float(target)-r['kl'])<=.0005 and abs(r['kl']-r['search'][-1][1])<1e-6
        x=s['acute-up']['D']-c['D']
        y=c['D']-a['D']
        margins=[s[k+'-'+target]['D']-a['D'] for k in ['noise','units']]
        assert all(abs(v-w)<1e-10 for v,w in zip([x,y,*margins],[z['increase'],z['decrease'],*z['margins']]))
        ok=x>=.05 and y>=.02 and min(margins)>=.01 and c['R']-a['R']<=.06 and a['lost']<=1
        assert ok==z['pass_screen']
        print(target,'acute D, drop D, noise, units, change R, change AUC, max loss, pass',
              ' '.join(f'{v:+.4f}' for v in [x,y,*margins,a['R']-c['R'],a['auc']-c['auc']]),a['lost'],ok)
    return s
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name)
        check(json.loads(Path(f).read_text()))
