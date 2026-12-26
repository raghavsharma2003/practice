"""Locked paired row bootstrap. All effects expressed as fractions, not percents."""
from pathlib import Path
import sys,json
import numpy as np

def analyze(data):
    rows=data['rows']
    n=len(rows)
    assert n==36
    idx=np.random.default_rng(91237).integers(n,size=(20000,n))
    def v(a,b):return np.array([r[a][b] for r in rows])
    def interval(num,den,subtract=None):
        def ratio(x,y):
            return np.r_[x.sum()/y.sum(),x[idx].sum(1)/y[idx].sum(1)]
        x=ratio(num,den)
        if subtract is not None:x-=ratio(*subtract)
        return [x[0],*np.quantile(x[1:],[.025,.975])]
    def passed(x):return bool(x[0]>=.05 and x[1]>0)
    clean=v('clean','distance')
    sham=v('sham','distance')
    effect=interval(clean-sham,clean)
    gate=passed(effect)
    report={'clean_h2':clean.mean(),'sham_closure':effect,'comparisons':{},'arms':{},'diagnostics':{}}
    for arm in ['noise','units']:
        for seed in [17,101,1009]:
            k=f'{arm}-{seed}'
            gap=interval(v(k,'distance')-sham,clean)
            dose=float(np.max(abs(v(k,'dose')-v('sham','dose'))))
            report['comparisons'][k]=dict(advantage=gap,max_abs_KL_error=dose)
            gate &= passed(gap) and dose<=1e-6
    residual=v('clean','rank_floor')
    report['rank_floor']=residual.mean()
    report['unbudgeted_max_closure']=1-residual.sum()/clean.sum()
    for k in ['sham','internal',*report['comparisons']]:
        meas=v(k,'distance')
        stats=dict(h2=meas.mean(),KL=v(k,'dose').mean(),closure=interval(clean-meas,clean),
                   rank_gain=interval(residual-v(k,'rank_floor'),residual),
                   top_changed=int(sum(v(k,'winner')!=v('clean','winner'))))
        if k in ('internal','sham'):
            floor=v(k,'budget_floor')
            stats.update(budget_max_closure=1-floor.sum()/clean.sum(),
                         beats_bound=int(sum(meas<floor-1e-8)))
        report['arms'][k]=stats
    for k in ['third','chatml','mismatch']:
        x,y=v(k,'clean'),v(k,'sham')
        report['diagnostics'][k]=dict(h2=x.mean(),sham_h2=y.mean(),closure=interval(x-y,x),
            self_minus_this=interval(clean-sham,clean,(x-y,x)))
    report['ability']={}
    for task in ['recipient','report','arithmetic','recipient_top1','donor_top1','donor_probability']:
        a,b=[np.array(data['ability'][k][task]) for k in ['chat','sham']]
        if task in ('recipient','report','arithmetic'):
            gate &= bool(np.all(np.sign(a)==np.sign(b)) and (a>0).mean()>=.8)
            a,b=a>0,b>0
        report['ability'][task]=[len(a),a.mean(),b.mean()]
    assert data['tokens']['chat-0']==data['tokens']['sham-0']
    report['cue_rates']={k:np.mean(x) for k,x in data['hits'].items()}
    report['numeric_gate']=bool(gate)
    return report

if __name__=='__main__':
    src=Path(sys.argv[1])
    out={m:analyze(json.loads((src/f'{m}.json').read_text())) for m in ['smol','qwen']}
    (src/'summary.json').write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for m,r in out.items():
        print(m,r['numeric_gate'],r['sham_closure'],r['ability'])
        for k,s in r['comparisons'].items():print(k,s['advantage'])
