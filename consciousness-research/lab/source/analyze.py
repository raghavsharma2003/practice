"""Compute the locked assignment test on saved full-vocabulary logits."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.special import softmax,expit,logsumexp

seeds=(17,101,1009)
random=[k+str(s) for k in ('gauss','units') for s in seeds]
arms=['clean','donor','joint','keys','values']

def measure(c,l,z,ids,scale=1.):
    p=np.exp(l)
    q=z-logsumexp(z)
    a,b=ids
    return dict(gap=z[a]-z[b],flip_prob=expit(z[b]-z[a]),
        raw=np.exp(q[ids]).tolist(),logp=q[ids].tolist(),winner=int(z.argmax()),dose=p@(l-q),scale=scale)

def match(c,l,z,target):
    from scipy.optimize import brentq
    p=np.exp(l)
    u=z-c
    # Same logit ray modulo translation. Center on max to avoid cancellation
    # when the clean winner also maximizes the displacement.
    u-=u.max()
    slope=-(p@u)
    if not slope>0.:raise ArithmeticError('constant displacement')
    def difference(alpha):
        return np.log(p@np.exp(alpha*u))+alpha*slope-target
    # The max-displacement set contributes at least one original p.
    hi=1.+(target-l[u==0].max())/slope
    a=brentq(difference,0.,hi,xtol=1e-12)
    assert a>0 and target>0
    return c+a*u,a

def score(files,i,j,ids):
    def read(k):return files[k][i,j].astype(float)
    c=read('clean')
    l=c-logsumexp(c)
    row={k:measure(c,l,read(k),ids) for k in arms}
    if j<6:
        target=row['keys']['dose']
        for k in random:
            z=read(k)
            row[k+'-raw']=measure(c,l,z,ids)
            y,a=match(c,l,z,target)
            row[k]=measure(c,l,y,ids,a)
            assert abs(row[k]['dose']-target)<1e-6
    return row

def summarize(blocks):
    assert len(blocks)==16 and all(len(b['rows'])==10 for b in blocks)
    rng=np.random.default_rng(17712)
    ix=rng.integers(16,size=(20000,16))
    def interval(v):
        v=np.asarray(v,float).reshape(16,-1).mean(1)
        return [v.mean(),*np.quantile(v[ix].mean(1),[.025,.975])]
    ids=np.array([b['ids'] for b in blocks])
    assert ids.shape==(16,10,2) and np.all(ids[:,:,0]!=ids[:,:,1])
    def get(k,key,n=6):
        return np.array([[r[k][key] for r in b['rows'][:n]] for b in blocks])
    base_correct=get('clean','gap')>0
    target=get('keys','flip_prob')
    result={}
    for k in arms+random+[s+'-raw' for s in random]:
        prob=get(k,'flip_prob')
        switched=(get(k,'gap')<0)&base_correct
        forced=get(k,'gap')<0
        winner=get(k,'winner')
        # Within each relation, score both possible sources. Equal source weights.
        x=dict(W=interval(prob),lead=interval(target-prob),wrong_rank=interval(forced),
               correct_rank=interval(get(k,'gap')>0),switch=interval(switched),
               wrong_top=interval(winner==ids[:,:6,1]),correct_top=interval(winner==ids[:,:6,0]),
               raw_wrong=interval(get(k,'raw')[:,:,1]),raw_coverage=interval(get(k,'raw').sum(2)),
               kl=interval(get(k,'dose')),all_six_wrong=int(forced.all(1).sum()),
               all_six_switch=int(switched.all(1).sum()),all_six_opposite_top=int((winner==ids[:,:6,1]).all(1).sum()),
               by_relation=[interval(prob[:,j::3]) for j in range(3)],
               group_switch=[interval(switched[:,cols]) for cols in [[0,1],[3,4],[2,5]]])
        if k in arms:
            # Use the donor's own order only for the intact donor. The three
            # composite states have no unique text. Expose both orientations.
            flip=int(k=='donor')
            g=get(k,'gap',10)[:,6:]
            w=get(k,'winner',10)[:,6:]
            x['ordinal_reference']='donor' if flip else 'recipient'
            x['ordinal_rank']=interval((1-2*flip)*g>0)
            x['ordinal_top']=interval(w==ids[:,6:,flip])
            x['ordinal_recipient']=interval(g>0)
            x['ordinal_donor']=interval(g<0)
        if k in random:
            x['scale']=np.quantile(get(k,'scale'),[0,.5,1]).tolist()
            x['max_error']=abs(get(k,'dose')-get('keys','dose')).max()
        result[k]=x
    key=result['keys']
    checks={}
    for k in ['clean','donor','joint']:checks[k]=result[k]['correct_rank'][0]>=.85
    checks['bound']=key['W'][0]>=2/3+.05 and key['W'][1]>2/3
    wrong=get('keys','gap')<0
    checks['rank']=3*int(wrong.sum())>2*wrong.size
    key['wrong_count']=int(wrong.sum())
    checks['directions']=all(x[0]>.5 for x in key['group_switch'])
    checks['unrestricted']=key['wrong_top'][0]>.5
    clean=result['clean']['ordinal_rank'][0]
    order=key['ordinal_rank'][0]
    checks['ordinal']=min(clean,order,result['donor']['ordinal_rank'][0])>=.80 and clean-order<=.05+1e-12
    for k in random:
        checks['dose-'+k]=result[k]['max_error']<1e-6 and result[k]['scale'][0]>0
        for s in (k,k+'-raw'):
            lead=result[s]['lead']
            checks[s]=lead[0]>=.1 and lead[1]>0
    # Stronger check defined in SELECT.md. Opposite sources share a flip
    # probability under each latent reassignment.
    evidence={}
    for k in arms:
        raw=get(k,'raw').reshape(16,2,3,2)
        lo=raw[:,:,:,1].max(1)
        hi=1.-raw[:,:,:,0].max(1)
        feasible=(lo<=hi+1e-10).all(1)&(lo.sum(1)<=2+1e-10)
        for i in range(3):
            feasible &= lo[:,i]<=hi[:,(i+1)%3]+hi[:,(i+2)%3]+1e-10
        p=get(k,'flip_prob').reshape(16,2,3).mean(1)
        evidence[k]=dict(allow_omissions=feasible.tolist(),
            infeasible_count=int((~feasible).sum()),raw_test=bool(result[k]['raw_wrong'][1]>2/3),
            over_five_sixths=bool(result[k]['W'][1]>5/6),
            min_unrestricted_weight=max(0.,p.mean(0).sum()-2.,(2*p.mean(0)-p.mean(0).sum()).max()))
    return dict(checks={k:bool(v) for k,v in checks.items()},gate=all(checks.values()),arms=result,
                diagnostic=evidence)

def run(m,path,out):
    folder=Path(path)/m
    answers=np.load(folder/'answers.npy')
    blocks=[]
    for off in range(0,16,4):
        files={k:np.load(folder/f'{k}-{off}.npy',mmap_mode='r') for k in arms+random}
        for i in range(4):
            ids=answers[off+i]
            rows=[score(files,i,j,ids[j]) for j in range(10)]
            blocks.append(dict(ids=ids.tolist(),rows=rows))
        print(m,off,flush=True)
    summary=summarize(blocks)
    print(m,summary['gate'],summary['checks'])
    print(summary['arms']['keys'])
    dest=Path(out)/f'{m}.triangle.json'
    dest.write_text(json.dumps(dict(blocks=blocks,summary=summary),indent=1,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
