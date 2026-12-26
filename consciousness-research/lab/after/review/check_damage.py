"""Blind damage audit of H and R. Run with NumPy. Rates and differences use fractions.

Each CSV line is family x anonymous arm x version. 'main' uses arm.top, arm.p and
base, 'batch' uses arm.batch and batch_base, and 'frozen' uses arm.frozen and base.
Only the first is the primary comparison. All averages equally weight lessons,
sign worlds and distinct rows within the specified subset. Delta = arm minus base.
Loss and rescue are unconditional frequencies per row. Accuracy always compares
the full-vocabulary next-token winner to the target ID. Probability mass = sum
of the two supplied probabilities. NLL is in nats. Joint correctness uses both
roles at matching block and presentation order. A swap requires that both roles
are correct in BOTH conflict worlds. A strict swap requires every order too.
An own_switch is correctness before AND after reversing the taught role's
own sign with the opposite role's sign fixed. Other_change records top-token
churn when the opposite sign changes while own sign is held fixed.
"""
import csv
import gzip
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
WORLDS = [[1,1],[1,-1],[-1,1],[-1,-1]]
FIXED = ['recall','arithmetic']


def load(family):
    with gzip.open(ROOT/(family+'.jsonl.gz'),'rt') as f:
        header=json.loads(next(f))
        lessons=[json.loads(s) for s in f]
    assert family == header['family'] and len(lessons) == 36
    keys=[(d['lesson']['seed'], d['lesson']['index']) for d in lessons]
    assert set(keys)=={(i,j) for i in header['seeds'] for j in range(header['count'])}
    rows=lessons[0]['test']
    for d in lessons:
        assert d['worlds']==WORLDS and len(d['test'])==len(rows)
        assert d['arms'].keys()==lessons[0]['arms'].keys()
        for r,s in zip(rows,d['test']):
            if r['kind'] in FIXED:
                assert r==s
            else:
                assert all(r[k]==s[k] for k in ('kind','role','order','block'))
    return lessons,rows,keys


def data(records,ids):
    p=np.array([r['p'] for r in records])
    top=np.array([r['top'] for r in records])
    assert p.shape==top.shape+(2,) and p.min()>0 and p.sum(-1).max()<1.00001
    return (np.broadcast_to(top, (len(ids),4,ids.shape[2])),
            np.broadcast_to(p,(len(ids),4,ids.shape[2],2)))


def preservation(kind,ii,rows,keys,ids,b,t):
    correct=ids[:,:,ii,0]
    ac0=b[0][:,:,ii]==correct
    ac1=t[0][:,:,ii]==correct
    diff=ac1.astype(int)-ac0
    p0,p1=b[1][:,:,ii,0],t[1][:,:,ii,0]
    da=diff.mean(2)
    worst=np.unravel_index(da.argmin(),da.shape)
    i,w=worst
    by_question=diff.mean((0,1))
    worst_q=by_question.argmin()
    p_question=(p1-p0).mean((0,1))
    def label(j):
        return rows[ii[j]]['text'].split('\n')[0]
    return dict(base=ac0.mean(),accuracy=ac1.mean(),delta=da.mean(),
                within_5pp=da.mean()>=-.05,loss=(diff<0).mean(),rescue=(diff>0).mean(),
                n_worlds_losing_over_5pp=int((da<-.05).sum()),
                n_lessons_losing_over_5pp=int((da.mean(1)<-.05).sum()),
                worst_lesson_world=da.min(),worst_lesson=da.mean(1).min(),
                worst_seed=min(da[[s==seed for s,_ in keys]].mean() for seed in {x[0] for x in keys}),
                worst_loss_id=str((keys[i],WORLDS[w])) if da.min()<0 else '',
                worst_item_delta=by_question.min(),
                worst_item=label(worst_q) if by_question.min()<0 else '',
                p_base=p0.mean(),p_delta=(p1-p0).mean(),nll_delta=np.log(p0/p1).mean(),
                p_worst_lesson_world=(p1-p0).mean(2).min(),
                p_worst_item_delta=p_question.min(),p_worst_item=label(p_question.argmin()),
                n_p_losses_over_20pp=int(((p1-p0)<-.2).sum()))


def preferences(kind,ii,rows,lessons,ids,b,t):
    # [lesson, world, item, role, order]
    assert [(rows[j]['block'],rows[j]['role'],rows[j]['order']) for j in ii]==[
        (x,y,z) for x in range(6) for y in range(3) for z in range(2)]
    if kind=='open':
        for d in lessons:
            assert all(d['test'][j]['text']==d['test'][k]['text'] for j,k in zip(ii[::2],ii[1::2]))
        for top,p in (b,t):
            assert np.array_equal(top[:,:,ii[::2]],top[:,:,ii[1::2]])
        ii=ii[::2]
    n=len(lessons)
    def shape(x):
        return x[:,:,ii].reshape(n,x.shape[1],6,3,len(ii)//18,*x.shape[3:])
    opts=shape(ids)
    assert np.all(opts==opts[:,:,:,:1,:1,:])
    top0,top=shape(b[0]),shape(t[0])
    p0,p=shape(b[1]),shape(t[1])
    target_ix=(np.array(WORLDS)<0)[None,:,None,:,None].astype(int)
    def taught(x):
        return x[:,:,:,:2]
    def new(x):
        return x[:,:,:,2]
    def pick(x):
        return np.where(target_ix==0,taught(x)[...,0],taught(x)[...,1])
    target=pick(opts)
    c0=taught(top0)==target
    c=taught(top)==target
    inpair=(taught(top)[...,None]==taught(opts)).any(-1)
    inpair0=(taught(top0)[...,None]==taught(opts)).any(-1)
    pair0,pair=taught(p0).sum(-1),taught(p).sum(-1)
    flips=[[2,3,0,1],[1,0,3,2]]
    own_swap=np.stack([c[:,flips[r]][:,:,:,r] & c[:,:,:,r] for r in (0,1)],axis=3)
    other_churn=np.stack([top[:,flips[1-r]][:,:,:,r]!=top[:,:,:,r] for r in (0,1)],axis=3)
    output=dict(base_acc=c0.mean(),acc=c.mean(),delta=c.mean()-c0.mean(),
                own_switch=own_swap.mean(),other_change=other_churn.mean(),
                target_p_delta=(pick(p)-pick(p0)).mean(),
                mass_base=pair0.mean(),mass_delta=(pair-pair0).mean(),
                nll_delta=np.log(pick(p0)/pick(p)).mean(),
                top_inpair_base=inpair0.mean(),top_inpair_delta=inpair.mean()-inpair0.mean(),
                top_change=(taught(top)!=taught(top0)).mean(),
                new_change=(new(top)!=new(top0)).mean(),
                new_mass_delta=(new(p).sum(-1)-new(p0).sum(-1)).mean(),
                new_top_inpair=(new(top)[...,None]==new(opts)).any(-1).mean(),
                new_top_inpair_base=(new(top0)[...,None]==new(opts)).any(-1).mean(),
                swap=c[:,[1,2]].all(axis=(1,3)).mean(),
                strict_swap=c[:,[1,2]].all(axis=(1,3,4)).mean())
    for key,jj in [('agree',[0,3]),('conflict',[1,2])]:
        a0,a=c0[:,jj],c[:,jj]
        def add(k,x):
            output[key+'_'+k]=x.mean()
        add('acc',a)
        add('delta',a.astype(int)-a0)
        add('joint',a.all(3))
        add('joint_delta',a.all(3).astype(int)-a0.all(3))
        add('loss',a0&~a)
        add('rescue',~a0&a)
        add('opposite_to_correct',~a0 & inpair0[:,jj] & a)
        add('mass_delta',(pair-pair0)[:,jj])
        add('target_p_delta',(pick(p)-pick(p0))[:,jj])
        add('top_inpair_delta',inpair[:,jj].astype(int)-inpair0[:,jj])
        add('off_pair_loss',inpair0[:,jj] & ~inpair[:,jj])
        add('both_p_down',(taught(p)[:,jj]<taught(p0)[:,jj]).all(-1))
        add('nll_delta',np.log(pick(p0)/pick(p))[:,jj])
        for role in (0,1):
            add('r'+str(role)+'_delta',(a.astype(int)-a0)[:,:,:,role])
    return output


def audit(family):
    lessons,rows,keys=load(family)
    ids=np.array([[r['ids'] for r in d['test']] for d in lessons])[:,None]
    assert np.all(ids[...,0]!=ids[...,1])
    for version in ('main','batch','frozen'):
        b=data([d['batch_base' if version=='batch' else 'base'] for d in lessons],ids)
        for arm in sorted(lessons[0]['arms']):
            states=[d['arms'][arm] for d in lessons]
            t=data(states if version=='main' else [d[version] for d in states],ids)
            out=dict(family=family,arm=arm,version=version)
            for kind in FIXED+['transfer','near','open']:
                ii=[i for i,r in enumerate(rows) if r['kind']==kind]
                result=(preservation(kind,ii,rows,keys,ids,b,t) if kind in FIXED
                        else preferences(kind,ii,rows,lessons,ids,b,t))
                out.update({kind+'_'+k:v for k,v in result.items()})
            yield out


if __name__=='__main__':
    lines=[line for f in 'HR' for line in audit(f)]
    with (ROOT/'damage.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=lines[0].keys())
        writer.writeheader()
        writer.writerows(lines)
    for cols in [['recall_delta','recall_loss','recall_worst_lesson_world','recall_worst_item_delta',
                  'recall_p_delta','arithmetic_p_delta','arithmetic_p_worst_lesson_world'],
                 ['transfer_'+k for k in ['agree_delta','agree_loss','conflict_delta','conflict_loss',
                 'conflict_rescue','conflict_joint_delta','swap','strict_swap','conflict_mass_delta',
                 'conflict_target_p_delta','new_change']],
                 ['open_'+k for k in ['base_acc','acc','top_change','new_change','mass_delta',
                                      'target_p_delta','conflict_delta','swap']]]:
        print('percent or pp',*cols)
        for row in lines:
            if row['version']=='main':
                print(row['family'],row['arm'],*(f'{100*row[c]:6.2f}' for c in cols))
