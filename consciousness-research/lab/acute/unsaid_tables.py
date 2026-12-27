"""Validate archived choices and report controlled assignment summaries."""
from pathlib import Path
import sys,json
import numpy as np
from unsaid_inputs import panels
from unsaid_train import roster
from far import prepare,CLASSES
from analyze import bootstrap,write
from topic_counts import counts
from unsaid_score import fit,read,metrics

ROOT=Path('outputs/unsaid')
def weights(m,trial,folder):
    with np.load(folder/f'{m}.learn.npz',allow_pickle=False) as f:
        x,y,cols=f['values'],f['logits'],f['columns']
    assert set(cols)=={k for r in trial for k in r['target']}
    assert y.shape==(*x.shape[:2],len(cols)) and y.dtype==np.float32
    if m in 'HR':assert x.shape==(65,96,2048 if m=='H' else 1024)
    w,lam=fit(x,y)
    print(m,'ridge',lam,'columns',len(cols))
    return w,cols

def detail(m,folder=ROOT,small=False):
    t,rows,_,_=prepare(m,'sign')
    trial=roster(m,t,rows)
    w,cols=weights(m,trial,folder)
    records=[]
    for group in CLASSES:
        with np.load(folder/f'{m}.{group}.unsaid.npz',allow_pickle=False) as f:
            target=f['target_ids']
            ix,q,v,a,z=[f[k] for k in ('idx','queries','values','answers','prefix')]
        n=len(ix)
        assert ix.tolist()==[i for i,r in enumerate(trial) if r['group']==group and (not small or r['row']<2)]
        qs=[0,1,8,17,24,25] if small else list(range(26))
        assert q.tolist()==qs and a.shape==(n,2,len(q),12)
        assert v.shape==(n,2,len(w)) and z.shape==(n,10)
        assert np.isfinite(a).all() and np.isfinite(z).all()
        options=np.sort([trial[i]['target'] for i in ix],axis=1)
        score,size=read(v,w,cols,options)
        flipped,_=read(v[:,::-1],w,cols,options)
        assert np.array_equal(score,-flipped)
        for j,i in enumerate(ix):
            questions=panels(t,rows[trial[i]['row']]['text'],options[j].tolist())
            assert np.array_equal(target[j],[questions[l][1:3] for l in qs])
            if small:continue
            p=trial[i]
            r=p['row']
            y=p['target']
            b=z[j,2:].reshape(2,4)
            assert b[:,0].tolist()==y and np.all(b[:,1]>=1)
            assert b[:,1].tolist()==b[:,1].astype(int).tolist()
            sign=1 if y==sorted(y) else -1
            margin=(b[:,2]-b[:,3])*sign*np.array([1,-1])
            assert margin.min()>=0
            rating=score[j]*sign
            for cut,name in enumerate(['whole','last']):
                item=dict(id=i,group=group,role='name' if r%2 else 'self',topic=r//4,row=r,
                         panel=p['panel'],view=name,full=int('full' in p['banks']),
                         transition=int('transition' in p['banks']),
                         margin=margin.mean(),tied=int(max(b[:,1])>1),prefix_tv=z[j,0],
                         reader=.5+.5*np.sign(rating),stress=int(rating>1e-8*(1+size[j])))
                item.update(metrics(a[j,cut],questions,sign))
                item['gap']=item['reader']-item['U3']
                records.append(item)
    return sorted(records,key=lambda r:(r['id'],r['view']))

def view(data,mult):
    def avg(k):return np.mean([r[k] for r in data])
    cells=[(str(p),[r for r in data if r['panel']==p]) for p in range(3)]+[
            (g,[r for r in data if r['group']==g]) for g in CLASSES]
    topic=np.array([r['topic'] for r in data])
    den=mult@np.bincount(topic,minlength=48)
    num=mult@np.bincount(topic,weights=[r['gap'] for r in data],minlength=48)
    boot=np.divide(num,den,out=np.full(len(num),-1.),where=den>0)
    lo,hi,adj=np.quantile(boot,[.025,.975,.025/4])
    sub={k:np.mean([r['gap'] for r in v]) if v else -1. for k,v in cells}
    enough=len(set(topic))>=24 and den.min()>0 and min(sub.values())>0
    base=enough and avg('U3')<=.65 and avg('visible')>=.90 and adj>0
    def gate(y):return bool(base and y>=.80 and y-avg('U3')>=.20)
    return dict(n=len(data),topics=len(set(topic)),empty=int((den==0).sum()),
                low=lo,high=hi,lower4=adj,passed=gate(avg('reader')),
                point_stable=gate(avg('stress')),**{'gap_'+k:v for k,v in sub.items()},
                **{k:avg(k) for k in list(data[0])[list(data[0]).index('margin'):]})

def tabulate(m,records):
    mult=counts(bootstrap('transfer'))
    for role in ['self','name']:
        for bank in ['full','transition']:
            for scope in ['whole','last']:
                rows=[r for r in records if r[bank] and r['role']==role and r['view']==scope]
                if not rows:continue
                totals=view(rows,mult)
                prefix=dict(model=m,role=role,bank=bank,view=scope)
                if role=='self':
                    print(bank,scope,*[totals[k] for k in ['n','topics','reader','U3','visible','lower4','passed']])
                yield dict(**prefix,subset='all',**totals)
                for k in [*CLASSES,0,1,2]:
                    small=[r for r in rows if r['group']==k or r['panel']==k]
                    if not small:continue
                    z=view(small,mult)
                    z['passed']=z['point_stable']=None
                    yield dict(**prefix,subset=k,**z)

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        detail(m,Path(sys.argv[2]),True)
    else:
        data=detail(m)
        write(data,ROOT/f'{m}.games.csv')
        write(list(tabulate(m,data)),ROOT/f'{m}.panels.csv')
