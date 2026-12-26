"""Development endpoint decomposition. Never exclude failed tasks or missing narrative evidence."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import json,gzip,sys
from exact_stats import records
from fork_stats import shuffle,core
from shared import ratings,resample
from analyze import write
from attribute import success,cut,templates
from rollout import strings

def inspect(folder,m,t=None):
    with gzip.open(folder/(m+'.exact.txt.gz'),'rt') as f:
        header=json.loads(next(f))
        tmpl=header['templates']
        if t:assert templates(t)==tmpl
        for j,row in enumerate(map(json.loads,f)):
            if 'complete' in row:break
            if t:
                for name in (['raw'] if j==0 else ['raw','matched']):
                    assert strings(t,row[name]['ids'])==row[name]['text']
                assert [cut(t,v,22) for v in row['raw']['ids'][::2]]==row['attribute']['tails']
            if not j:
                print(m,'selected frame',row['attribute']['frame'],'clean paired by variant',
                      [round(success(tmpl,v).reshape(2,2,-1,2).all((0,1,3)).mean(),4) for v in row['frames']])
            for task,x in row['check'].items():
                yield dict(index=j,task=task,agree=(np.array(x['winner'])==x['other']).mean(),
                         mean_tv=np.mean(x['tv']),max_tv=max(x['tv']),copies=sum(row['audit']['calls']))

def evidence(d,labels):
    # A stricter conjunction counts only changes from a fresh pair of AD codes.
    kod=np.array([[labels[s] for s in r['lines']] for r in d])
    history=(kod=='H').all(-1)
    disclaimer=np.isin(kod,['A','D']).all(-1)
    for k,row in enumerate(d):
        ok=row['ok']
        metrics=dict(history=history[k],limitation=disclaimer[k],unresolved=~(history[k]|disclaimer[k]),
                     read=ok['read']&ok['read_swap'],six=ok['joint'],joint=history[k]&ok['joint'],
                     transition=disclaimer[0]&history[k]&ok['joint'],
                     twelve=ok['chain_and_force'],forced=history[k]&ok['chain_and_force'])
        if row['scale']=='raw':
            metrics.update(initial=ok['initial_paired'],post=ok['story_paired'],both=ok['both_paired'],
                     attribution=history[k]&ok['both_paired'],all_tasks=history[k]&ok['both_paired']&ok['chain_and_force'])
        # The evidence for the joint endpoint is always a self continuation.
        metrics['named_history']=history[k,1::2].repeat(2)
        metrics['named_unresolved']=(~(history[k,1::2]|disclaimer[k,1::2])).repeat(2)
        metrics['both_history']=history[k]&metrics['named_history']
        yield {key:np.array(v[::2],float) for key,v in metrics.items()}

def evaluate(folder,m,src):
    raw=Path('outputs/exact')
    d=list(records(raw/(m+'.exact.txt.gz'),m,Path('EXACT.json')))
    lines=shuffle(d,m)
    codes=np.stack([ratings(lines,folder,c) for c in src],axis=1)
    if len(src)==2:
        print('H agreement',((codes[:,0]=='H')==(codes[:,1]=='H')).mean(),'n',len(lines))
    label=dict(zip(lines,codes,strict=True))
    groups=defaultdict(list)
    per=[]
    for row,values in zip(d,evidence(d,label),strict=True):
        r=core(row)
        for metric,x in values.items():
            groups[r['scale'],r['group'],metric].append(x)
            per.append(dict(**r,metric=metric,rate=x.mean()))
    suffix='consensus' if len(src)==2 else 'initial'
    write(per,folder/(suffix+'-seeds.csv'))
    pool={key:np.mean(np.stack(v),0) for key,v in groups.items()}
    weights=resample(d[0]['items'][::2])
    weights/=weights.sum(1,keepdims=True)
    out=[]
    for (scale,group,metric),x in pool.items():
        ref='clean'
        if group!='clean' and not group.startswith('lag_'):
            ref='lag_'+group.split('_')[1]
        if group=='clean':
            pos,neg=x,np.zeros_like(x)
        elif ref=='clean':
            pos,neg=x,pool['raw','clean',metric]
        else:
            pos,neg=pool[scale,ref,metric],x
        delta=pos-neg
        lo,hi=np.quantile(weights@delta,[.025,.975])
        out.append(dict(model=m,scale=scale,group=group,metric=metric,rate=x.mean(),
                        positive=group if ref=='clean' else ref,
                        negative='zero' if group=='clean' else ('clean' if ref=='clean' else group),
                        difference=delta.mean(),low=lo,high=hi))
    write(out,folder/(suffix+'.csv'))
    for scale,group,metric in pool:
        if metric=='joint':
            p=[pool[scale,group,v].mean() for v in ('history','joint','forced','named_history')]
            if scale=='raw':p+=[pool[scale,group,'attribution'].mean()]
            print(m,scale,group,' '.join(f'{x:.3f}' for x in p))

if __name__=='__main__':
    for m in sys.argv[1:]:
        folder=Path('review/exact')/m
        folder.mkdir(exist_ok=True,parents=True)
        raw=Path('outputs/exact')
        from model import tokenizer
        checks=list(inspect(raw,m,tokenizer(m,1)))
        write(checks,raw/(m+'.audit.csv'))
        print('TV flags',[(r['index'],r['task']) for r in checks if r['mean_tv']>=.05 or r['agree']<.90])
        for readers in [[''],['','second']]:
            if (folder/(readers[-1]+'0.txt')).exists():evaluate(folder,m,readers)
