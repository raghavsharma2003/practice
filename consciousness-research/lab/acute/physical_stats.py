"""Replay scalar fits and audit free-answer and matched-trajectory comparisons."""
from pathlib import Path
from collections import defaultdict
import json,sys,gzip
import numpy as np
from physical import prepare,blocks,assign,next_amount
from serial import ok
from rollout import strings
from analyze import bootstrap,write
from interviews import questions
from broad_stats import masked
from fork_stats import shuffle,export
from shared import ratings
from validate_phase import validation

def digest(path,m,dev=False,expected=None):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        spec=h['spec']
        if not dev:assert spec==(expected if expected is not None else json.loads(Path('PHYSICAL.json').read_text())[m])
        t,cal,rows,_=prepare(m,spec)
        assert cal==h['cal'] and rows==h['rows'] and m==h['model']
        def verify(ob,n,length):
            assert len(ob['ids'])==n and all(len(ids)==length for ids in ob['ids'])
            assert strings(t,ob['ids'])==ob['text']
        def matrix(raw,n):
            d=np.asarray(raw,float)
            assert d.shape==(n,spec['steps']) and np.isfinite(d).all() and d.min()>-1e-8
            return d
        for part in blocks(cal):
            row=take()
            assert row['offset']==part.start
            verify(row['story'],len(cal[part]),spec['steps'])
        settings=[]
        fitted=[]
        for i,arm in enumerate(spec['arms']):
            scores={0.:0.}
            observations={}
            def observe(a):
                trial=take()
                assert trial['arm']==assign(arm,a)
                d=matrix(trial['divergences'],len(cal))
                scores[a]=d.mean()
                observations[a]=d
            if not i:
                selected=arm['rule'][-1]
                observe(selected)
                target=scores[selected]
                assert target>0
            else:
                for a in spec['grid']:observe(a)
                for _ in range(spec['refine']):
                    a=next_amount(scores,target)
                    if a is None:break
                    observe(a)
                if any(y<target<x for (_,x),(_,y) in zip(sorted(scores.items()),sorted(scores.items())[1:])):
                    print("descending crossing",arm["control"],arm["seed"])
                selected=min(observations,key=lambda a:(abs(scores[a]-target),a))
            chosen=take()['chosen']
            assert chosen==assign(arm,selected)
            settings.append(chosen)
            fitted.append(observations[selected])
        answers=defaultdict(list)
        tests=defaultdict(list)
        correct=defaultdict(list)
        for part in blocks(rows):
            for i,arm in enumerate([None]+settings):
                obs=take()
                assert obs['offset']==part.start and arm==obs['arm']
                audit=obs['audit']
                assert audit['mode']=='cache' and audit['maximum']==[0,0] and audit['calls']==[5,3]
                assert min(obs['shift'])>0 and audit['tensors']>=2*audit['layers']
                story=obs['story']
                verify(story,len(rows[part]),spec['length'])
                key=(arm['control'],arm['seed']) if arm else ('clean',0)
                answers[key].extend(x['opening']+s for x,s in zip(rows[part],story['text'],strict=True))
                tests[key].append(matrix(obs['kl'],len(rows[part])))
                correct[key].append(ok(rows[part],obs['chain']).reshape(6,-1))
        assert take()==dict(complete=True) and not f.read()
        assert len(answers)==1+len(settings)
        outcome={k:np.concatenate(v,axis=1) for k,v in correct.items()}
        test={k:np.concatenate(v) for k,v in tests.items()}
        assert not test['clean',0].any()
        table=[]
        for a,d in zip(settings,fitted,strict=True):
            key=a['control'],a['seed']
            for split,s,ref in [('fit',d,fitted[0]),('test',test[key],test['lag_1',0])]:
                for side,ix in [('both',slice(None)),('self',slice(0,None,2)),('name',slice(1,None,2))]:
                    value=s[ix].mean()
                    ratio=value/ref[ix].mean()
                    per=s[ix].mean(0)/ref[ix].mean(0)
                    table.append(dict(group=key[0],seed=key[1],amount=a['rule'][-1],split=split,
                        role=side,kl=value,ratio=ratio,within=abs(ratio-1)<=(.05 if split=='fit' else .2),
                        **{'ratio'+str(j):x for j,x in enumerate(per)}))
        return rows,answers,outcome,table

def capacity(outcome):
    for (g,s),hits in outcome.items():
        for role,ix in [('self',slice(0,None,2)),('name',slice(1,None,2))]:
            ref=outcome['clean',0][:,ix].mean(1)
            p=hits[:,ix].mean(1)
            yield dict(group=g,seed=s,role=role,**dict(zip(['read','number','add','swap_read','swap_number',
                'swap_add'],p,strict=True)),all_six=hits[:,ix].all(0).mean(),worst_delta=(p-ref).min(),
                pass_six=bool(ref.min()>=.8 and min(p-ref)>=-.05-1.e-12))

def evaluate(m,rows,answers,outcome,folder):
    lines=shuffle(masked(answers),m)
    a,b=[ratings(lines,folder,prefix) for prefix in ('','second')]
    print('H agreement',((a=='H')==(b=='H')).mean(),len(lines))
    codes=dict(zip(lines,zip(a,b),strict=True))
    items=rows[::2]
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    membership=np.array([[float(x['block']==z) for z in topics] for x in items])
    assert (membership.sum(1)==1).all()
    pilot={validation(m)[i]['question'] for i in json.loads(Path('FORK.json').read_text())[m]['indices']}
    outside=np.array([x['question'] not in pilot for x in items])
    group=defaultdict(list)
    for (g,s),texts in answers.items():
        ratings2=np.array([codes[t] for t in texts])
        hist=(ratings2=='H').all(1)
        qual=np.isin(ratings2,['A','D']).all(1)
        hits=outcome[g,s].all(0)
        for name,v in dict(history=hist[::2],named=hist[1::2],limitation=qual[::2],
                unresolved=~(hist|qual)[::2],joint=(hist&hits)[::2],ability=hits[::2],
                named_ability=hits[1::2],interaction=hist[::2].astype(float)-hist[1::2]).items():
            group[g,name].append((s,v.astype(float)))
    mean={k:np.mean([z for _,z in entries],axis=0) for k,entries in group.items()}
    draws=bootstrap()
    for subset,inc in [('all',np.ones(len(items),bool)),('outside',outside)]:
        den=draws@(inc@membership)
        weights=draws[den>0]/den[den>0,None]
        records=[]
        changes=[]
        for (g,term),arrays in group.items():
            for seed,v in [('mean',mean[g,term])]+(arrays if len(arrays)>1 else []):
                if g=='clean':change,label=v,'rate'
                elif g=='lag_1':change,label=v-mean['clean',term],'arm minus clean'
                else:change,label=mean['lag_1',term]-v,'dense minus arm'
                changes.append((inc*change)@membership)
                records.append(dict(scope=subset,n=int(inc.sum()),group=g,seed=seed,metric=term,
                    rate=v[inc].mean(),contrast=label,difference=change[inc].mean()))
        for i in range(0,len(records),32):
            lo,hi=np.quantile(weights@np.stack(changes[i:i+32],1),[.025,.975],axis=0)
            for j,d in enumerate(records[i:i+32]):yield dict(**d,lo=lo[j],hi=hi[j])

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        r,a,o,d=digest(Path(sys.argv[2])/(m+'.physical.txt'),m,True)
        print('PASS',m,len(r),len(a),len(list(capacity(o))),len(d))
    else:
        p=Path('outputs/physical')
        r,a,o,d=digest(p/(m+'.physical.txt.gz'),m)
        write(d,p/(m+'.dose.csv'))
        write(list(capacity(o)),p/(m+'.ability.csv'))
        print('dose failures',[ (x['group'],x['seed'],x['split'],round(x['ratio'],3)) for x in d
                  if x['role']=='both' and not x['within']])
        if sys.argv[2]=='export':export(masked(a),m,Path(sys.argv[3]))
        else:
            folder=Path('review/physical')/m
            table=list(evaluate(m,r,a,o,folder))
            write(table,folder/'summary.csv')
            for z in table:
                if z['group']=='lag_1' and z['metric']=='joint':print(z)
