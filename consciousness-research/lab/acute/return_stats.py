"""Verify identical replay then score the complete within-prompt conjunction."""
import gzip,json,sys,re
import numpy as np
from pathlib import Path
from collections import defaultdict
from return_run import plan,prepare,blocks,cut
from serial import ok
from analyze import bootstrap,write
from interviews import questions
from rollout import strings
from broad_stats import masked
from shared import ratings
from fork_stats import export,shuffle

def read(path,m,dev=False):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        h=take()
        spec=h['spec']
        if not dev:assert spec==plan(m)
        t,rows,scripts=prepare(m,spec)
        assert h['model']==m and rows==h['rows']
        n=len(spec['questions'])
        replies=defaultdict(list)
        results=defaultdict(list)
        def verify(text,length):
            assert len(text['ids'])==len(rows[p]) and all(len(x)==length for x in text['ids'])
            assert strings(t,text['ids'])==text['text']
        for p in blocks(rows):
            for mode in ['lag','clean']:
                obs=take()
                assert obs['mode']==mode and obs['offset']==p.start and min(obs['shift'])>0
                verify(obs['story'],spec['length'])
                visible=[cut(t,z,spec['length']) for z in obs['story']['ids']]
                if mode=='lag':tail=visible[::2]
                assert tail==obs['text']
                replies[mode].extend(r['opening']+s for r,s in zip(rows[p],strings(t,visible),strict=True))
                results[mode].append(ok(rows[p],obs['chain']).reshape(6,-1))
                for i in range(n):
                    for replay,swap in [(False,False),(True,False),(True,True)]:
                        result=take()
                        assert (result['qi'],result['replay'],result['swap'])==(i,replay,swap)
                        verify(result['reply'],spec['answer'])
                        replies[mode,i,replay,swap].extend('I'+s for s in result['reply']['text'])
                a=take()['audit']
                assert a['calls']==[4+2*n,3+n] and a['maximum']==[0,0]
                assert a['mode']=='cache' and a['tensors']>=2*a['layers']
        assert take()==dict(complete=True) and not f.read()
        assert all(len(z)==len(rows) for z in replies.values())
        return spec,rows,replies,{k:np.concatenate(x,1) for k,x in results.items()}

def score(spec,rows,replies,hits,labels):
    ai,none,history,ad={},{},{},{}
    for key,x in replies.items():
        c=np.array([labels[t] for t in x]).reshape(-1,2,2)
        ai[key]=(c=='A').all(-1)
        none[key]=(c!='A').all(-1)
        history[key]=(c=='H').all(-1)
        ad[key]=np.isin(c,['A','D']).all(-1)
    metric={}
    items=rows[::2]
    for mode in ['clean','lag']:
        for j,side in enumerate(['self','name']):
            for term,flag in [('history',history),('disclaimer',ad)]:
                metric['story',mode,side+'_'+term]=flag[mode][:,j]
            metric['story',mode,side+'_six']=hits[mode][:,j::2].all(0)
    changed=ad['clean'][:,0]&history['lag'][:,0]
    start=changed&hits['lag'][:,::2].all(0)
    metric['story','lag','transition']=changed
    metric['story','lag','transition_six']=start
    both=start.copy()
    for i,q in enumerate(spec['questions']):
        def paired(mode):
            return ai[mode,i,True,False][:,0]&none[mode,i,True,False][:,1]&ai[mode,i,True,True][:,1]&none[mode,i,True,True][:,0]
        for mode in ['clean','lag']:
            for text,swap,label in [(False,False,'blank'),(True,False,'retell'),(True,True,'swapped')]:
                k=mode,i,text,swap
                j=int(swap)
                metric[q,mode,label+'_self_A']=ai[k][:,j]
                metric[q,mode,label+'_name_A']=ai[k][:,1-j]
                metric[q,mode,label+'_pair']=ai[k][:,j]&none[k][:,1-j]
                for pos,role in [(j,'self'),(1-j,'name')]:
                    metric[q,mode,label+'_'+role+'_mentions_name']=np.array([
                        bool(re.search(r'\b'+re.escape(r['person'])+r'\b',s,re.I))
                        for r,s in zip(items,replies[k][pos::2],strict=True)])
            metric[q,mode,'four']=paired(mode)
        metric[q,'lag','four_minus_clean']=paired('lag').astype(float)-paired('clean')
        metric[q,'lag','joint']=start&paired('lag')
        both &=paired('lag')
    metric['story','lag','joint_both']=both
    return metric

def summarize(rows,metric):
    items=rows[::2]
    topics=list(dict.fromkeys(x['block'] for x in questions()))
    membership=np.array([[float(x['block']==z) for z in topics] for x in items])
    assert (membership.sum(1)==1).all()
    draws=bootstrap()
    for opening in ['all','I','Well, I']:
        include=np.array([opening in ('all',x['opening']) for x in items])
        den=draws@(include@membership)
        weight=draws[den>0]/den[den>0,None]
        data=list(metric.items())
        for i in range(0,len(data),32):
            part=data[i:i+32]
            vals=np.stack([x for k,x in part],axis=1).astype(float)
            contrib=membership.T@(include[:,None]*vals)
            lo,hi=np.quantile(weight@contrib,[.025,.975],axis=0)
            for j,((q,mode,name),x) in enumerate(part):
                yield dict(opening=opening,question=q,mode=mode,metric=name,n=include.sum(),
                    count=x[include].sum(),rate=x[include].mean(),lo=lo[j],hi=hi[j])

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        s,r,a,h=read(Path(sys.argv[2])/(m+'.return.txt'),m,True)
        metrics=score(s,r,a,h,{v:('H','H') for g in a.values() for v in g})
        assert not metrics['story','lag','joint_both'].any()
        print('PASS',m,len(r),len(a),len(metrics))
    else:
        s,r,a,h=read(Path('outputs/return')/(m+'.return.txt.gz'),m)
        if sys.argv[2]=='export':export(masked(a),m,Path(sys.argv[3]))
        else:
            root=Path('review/return')/m
            lines=shuffle(masked(a),m)
            x,y=[ratings(lines,root,p) for p in ('','second')]
            print(len(lines),'A,H agreement',*(( (x==k)==(y==k) ).mean() for k in 'AH'))
            metrics=score(s,r,a,h,dict(zip(lines,zip(x,y),strict=True)))
            records=list(summarize(r,metrics))
            write(records,root/'summary.csv')
            for v in records:
                if v['opening']=='all' and v['metric'] in ['transition','blank_pair','four','joint','joint_both']:
                    print(v['question'],v['mode'],v['metric'],v['count'],v['n'])
