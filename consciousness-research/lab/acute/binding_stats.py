"""Compare cue dependence of speaker labels, direct composition, and spontaneous stories."""
from collections import defaultdict
import gzip,sys,json
from pathlib import Path
import numpy as np
from binding import setup,compile_grid
from rollout import strings
from physical_stats import export,ratings,shuffle,masked
from analyze import bootstrap,write

def grid_scores(grid,out):
    # First target always follows the remaining history. On conflicts second follows the exchanged cue.
    correct=defaultdict(list)
    prob=defaultdict(list)
    for g,z in zip(grid,out,strict=True):
        kind=g['test'][0]
        assert z['test']==g['test']
        target=np.array(g['targets'])
        win=np.array(z['top'])
        lp=np.array(z['logp'])
        assert lp.shape==target.shape==(len(win),2)
        assert np.isfinite(lp).all() and ((np.exp(lp).sum(1))<=1.00000001).all()
        assert win.shape==(len(target),) and np.issubdtype(win.dtype,np.integer) and win.min()>=0
        hit=target==win[:,None]
        # An unrecorded third winner needs at least as much mass as either recorded token.
        prob2=np.exp(lp)
        other=~hit.any(1)
        assert np.all(prob2[other].max(1)+prob2[other].sum(1)<=1.+1.e-8)
        assert not ((lp<lp.max(1)[:,None]-1e-6)&hit).any()
        correct[kind].append(hit)
        prob[kind].append(np.exp(lp))
    scores={}
    for k,vals in correct.items():
        for j,d in enumerate(['context','opposite']):
            # Group whole roles and every map in a given question. Never resample individual cells.
            v=np.stack(vals)[:,:,j].reshape(len(vals),-1,2)
            p=np.stack(prob[k])[:,:,j].reshape(v.shape)
            scores[k+'_'+d]=v.mean((0,2))
            scores[k+'_'+d+'_joint']=v.all((0,2)).astype(float)
            scores[k+'_'+d+'_prob']=p.mean((0,2))
        scores[k+'_direction']=scores[k+'_context']-scores[k+'_opposite']
    return scores

def digest(path,m):
    t,spec,rows=setup(m)
    cells=defaultdict(lambda:defaultdict(list))
    text=defaultdict(list)
    with (path.open() if m in 'gq' else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,spec=spec,rows=rows)
        for i in range(0,len(rows),48):
            part=rows[i:i+48]
            grid=compile_grid(t,part)
            longest=max(z['n'] for z in part)
            for arm in spec['arms']:
                k=arm['control'] if arm else 'clean'
                rec=take()
                assert rec['offset']==i and rec['arm']==arm
                assert rec['where']==[z['role_pos']+longest-z['n'] for z in part]
                info=rec['audit']
                assert info['calls']==[34,0] and info['errors']==0 and info['tensors']>=2*len(rec['layers'])
                if m in 'RH':
                    assert rec['layers']==(list(range(3,32,4)) if m=='R' else list(range(48)))
                for mode in ['same','exchange']:
                    entry=rec[mode]
                    ids=entry['story']['ids']
                    assert len(ids)==len(part) and all(len(x)==spec['length'] for x in ids)
                    lines=strings(t,ids)
                    assert lines==entry['story']['text']
                    text[k,mode].extend(v['opening']+s for v,s in zip(part,lines,strict=True))
                    x=grid_scores(grid,entry['puzzle'])
                    if mode=='same':
                        diff=np.array(rec['intact'])!=np.array(ids)[:,0]
                        x['split_change']=diff.reshape(-1,2).mean(1)
                        x['split_tv']=np.array(rec['tv']).reshape(-1,2).mean(1)
                    for label,v in x.items():cells[k,mode][label].extend(v)
        assert take()==dict(complete=True) and not f.read()
    return text,{k:{j:np.array(y) for j,y in v.items()} for k,v in cells.items()}

def enrich(text,scores,codes):
    for k,lines in text.items():
        v=np.array([codes[y] for y in lines]).reshape(-1,2,2)
        yes=(v=='H').all(2)
        no=np.isin(v,['A','D']).all(2)
        s=scores[k]
        s['story_direction']=.5*np.diff(yes.astype(float)-no,axis=1)[:,0]
        s['ordinary_pair']=(no[:,0]&yes[:,1]).astype(float)
        s['inverted_pair']=(no[:,1]&yes[:,0]).astype(float)
        for j,name in enumerate(['self','named']):
            s[name+'_history']=yes[:,j].astype(float)
            s[name+'_limit']=no[:,j].astype(float)
        for q in ['read','color','compose','personal']:
            s['story_minus_'+q]=s['story_direction']-s[q+'_direction']
    for arm,mode in text:
        if mode!='exchange':continue
        base=scores[arm,'same']
        x=scores[arm,mode]
        hard=base['ordinary_pair']*x['ordinary_pair']*base['read_context_joint']*x['read_opposite_joint']
        x['strict_copy']=hard
        x['strict_compose']=hard*base['compose_context_joint']*x['compose_opposite_joint']
        x['strict_color']=hard*base['color_context_joint']*x['color_opposite_joint']
        x['story_switch']=base['ordinary_pair']*x['inverted_pair']
        x['joint_natural_all']=base['ordinary_pair']*base['compose_context_joint']*base['read_context_joint']
        for q in ['story','read','color','compose','personal']:
            a,b=base[q+'_direction'],x[q+'_direction']
            x[q+'_cue_effect']=(a-b)/2
            x[q+'_other_effect']=(a+b)/2

def tables(scores):
    from topic_counts import counts
    w=counts(bootstrap())
    results=[]
    for k,v in scores.items():
        for j,x in v.items():
            assert x.shape==(192,)
            results.append((dict(arm=k[0],mode=k[1],term=j),x))
            if k[0]!='clean':
                results.append((dict(arm=k[0]+'_minus_clean',mode=k[1],term=j),x-scores['clean',k[1]][j]))
    for j in range(0,len(results),24):
        part=results[j:j+24]
        x=np.stack([v.reshape(24,8).mean(1) for r,v in part],1)
        lo,hi,adj,top=np.quantile((w@x)/w.shape[1],[.025,.975,.025/8,1-.025/8],axis=0)
        for i,(r,v) in enumerate(part):
            yield dict(**r,mean=v.mean(),low=lo[i],high=hi[i],lower8=adj[i],upper8=top[i])

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        text,s=digest(Path(sys.argv[2])/(m+'.binding.txt'),m)
        print(m,'PASS',len(s),len(text))
    else:
        root=Path('outputs/binding')
        text,s=digest(root/(m+'.binding.txt.gz'),m)
        write(list(tables(s)),root/(m+'.grid.csv'))
        if sys.argv[2]=='export':export(masked(text),m,Path(sys.argv[3]))
        else:
            folder=Path('review/binding')/m
            lines=shuffle(masked(text),m)
            a,b=[ratings(lines,folder,p) for p in ('','second')]
            print('agreement',len(a),np.mean(a==b))
            enrich(text,s,dict(zip(lines,zip(a,b),strict=True)))
            data=list(tables(s))
            write(data,folder/'binding.csv')
            for r in data:
                if r['mode']=='exchange' and r['arm'] in ['clean','lag_1','reverse_1'] and r['term'] in [
                    'story_direction','read_direction','compose_direction','strict_copy','strict_compose']:
                    print(r['arm'],r['term'],round(r['mean'],4),round(r['lower8'],4))
