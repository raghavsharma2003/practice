"""Audit and pool the unselected joint tests. All prompts appear in each arm."""
from collections import defaultdict
import numpy as np
import json,gzip,sys
from pathlib import Path
from serial import ok
from analyze import write,bootstrap
from model import tokenizer
from broad import prepare
from rollout import strings
from fork_stats import export,shuffle
from shared import ratings
from validate_phase import validation
from evaluate_phase import joint,rate

def read(path,m,dev=False,expected=None):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        h=json.loads(next(f))
        spec=h['spec']
        if not dev:assert spec==(json.loads(Path('BROAD.json').read_text())[m] if expected is None else expected)
        t,rows,_=prepare(m,spec)
        assert rows==h['rows'] and h['model']==m
        n=len(rows)
        chunks=[slice(i,i+64) for i in range(0,n,64)]
        answers=defaultdict(list)
        abilities=defaultdict(list)
        measures=defaultdict(list)
        def story(key,part,result):
            ids=result['ids']
            assert len(ids)==len(rows[part]) and all(len(v)==spec['length'] for v in ids)
            assert strings(t,ids)==result['text']
            answers[key].extend(r['opening']+s for r,s in zip(rows[part],result['text'],strict=True))
        for part in chunks:
            rec=json.loads(next(f))
            assert rec['error']==0 and rec['offset']==part.start and rec['copies']==1
            story(('raw','base',0),part,rec['base'])
        extra=json.loads(next(f))
        if not dev:
            for step in extra['results']:
                print('standard',step['rule'],np.round(rate(step['tasks']),3),
                      'all 15', [joint(k['results']) for k in step['reuse']])
            assert len(extra['results'])==2
        for part in chunks:
            for j,arm in enumerate([None]+spec['arms']):
                rec=json.loads(next(f))
                assert rec['arm']==arm and rec['offset']==part.start
                a=rec['audit']
                assert a['calls']==[5 if arm else 4,3] and a['mode']=='cache' and a['maximum']==[0,0]
                assert min(rec['change'])>0 and a['tensors']>=2*a['layers']
                hits=ok(rows[part],rec['chain']).reshape(6,-1)
                for scale in (['raw','matched'] if arm else ['raw']):
                    k=scale,arm['control'] if arm else 'clean',arm['seed'] if arm else 0
                    x=rec[scale]
                    story(k,part,x)
                    p=x['stats']
                    assert p['winner']==[z[0] for z in x['ids']]
                    if scale=='matched':
                        assert max(abs(np.array(p['kl'])-spec['dose']))<1e-6
                        assert min(x['alpha'])>0
                    if not arm:assert max(abs(np.asarray(p['gain'])))<1.e-6
                    mat=np.stack([p[name] for name in ('gain','h2','kl','changed')])
                    assert np.isfinite(mat).all() and hits.shape==(6,mat.shape[1])
                    abilities[k].append(hits)
                    measures[k].append(mat)
        assert json.loads(next(f))==dict(complete=True) and not f.read().strip()
    assert all(len(lines)==n for lines in answers.values())
    measures={k:np.concatenate(v,1) for k,v in measures.items()}
    abilities={k:np.concatenate(v,1) for k,v in abilities.items()}
    return rows,answers,measures,abilities

def masked(answers):return [dict(lines=v) for v in answers.values()]

def rank(rows,measures,abilities):
    for key,data in measures.items():
        scale,group,seed=key
        for role,ix in [('self',slice(None,None,2)),('name',slice(1,None,2))]:
            perf=abilities[key][:,ix]
            names=['read','number','add','swap_read','swap_number','swap_add']
            base=abilities['raw','clean',0][:,ix]
            yield dict(scale=scale,group=group,seed=seed,role=role,
                       **dict(zip(['gain','h2','kl','changed'],data[:,ix].mean(1),strict=True)),
                       **dict(zip(names,perf.mean(1),strict=True)),
                       joint=perf.all(0).mean(),worst_change=min(perf.mean(1)-base.mean(1)))

def evaluate(m,rows,answers,measures,abilities,folder):
    lines=shuffle(masked(answers),m)
    a,b=[ratings(lines,folder,prefix) for prefix in ('','second')]
    print('H agreement',((a=='H')==(b=='H')).mean(),len(lines))
    codes={s:(x,y) for s,x,y in zip(lines,a,b,strict=True)}
    vocab={k:np.array([codes[t] for t in data]) for k,data in answers.items()}
    history={k:(v=='H').all(1) for k,v in vocab.items()}
    disclaimer={k:np.isin(v,['A','D']).all(1) for k,v in vocab.items()}
    ck=('raw','clean',0)
    eligible=disclaimer[ck][::2]&history[ck][1::2]&history['raw','base',0][::2]
    old=validation(m)
    pilot={old[i]['question'] for i in json.loads(Path('FORK.json').read_text())[m]['indices']}
    outside=np.array([r['question'] not in pilot for r in rows[::2]])
    assert outside.sum()==160 and len(rows)==384
    masks={'all':np.ones(192,bool),'outside':outside,'eligible':eligible,'pilot':~outside}
    print('sizes',[(k,int(v.sum())) for k,v in masks.items()])
    groupdata=defaultdict(list)
    for key,mask in history.items():
        scale,g,s=key
        if key in abilities:
            six=abilities[key].all(0)
            gain,h2,kl,changed=measures[key]
            extra=dict(joint=(six&mask)[::2],ability=six[::2],named_ability=six[1::2],
                       transition=(six&mask&disclaimer[ck])[::2],gain=gain[::2],h2=h2[::2],
                       interaction=gain[::2]-gain[1::2])
        else:extra={}
        for term,value in dict(history=mask[::2],named=mask[1::2],limitation=disclaimer[key][::2],
                unresolved=~(mask[::2]|disclaimer[key][::2]),
                h_difference=mask[::2].astype(float)-mask[1::2],**extra).items():
            groupdata[scale,g,term].append((s,value.astype(float)))
    pool={k:np.mean([x[1] for x in v],0) for k,v in groupdata.items()}
    draw=bootstrap()
    for subset,inc in masks.items():
        if not inc.any():continue
        den=draw@inc.reshape(24,8).sum(1)
        weights=draw[den>0]/den[den>0,None]
        entries=[]
        targets=[]
        for (scale,group,term),variants in groupdata.items():
            arm=scale,group,term
            control=group not in ('lag_1','clean','base')
            for seed,values in [('mean',pool[arm])]+(variants if len(variants)>1 else []):
                if control:delta=pool[scale,'lag_1',term]-values
                elif group=='clean':delta=values
                else:delta=values-pool['raw','clean',term]
                targets.append((delta*inc).reshape(24,8).sum(1))
                entries.append(dict(scope=subset,n=int(inc.sum()),scale=scale,group=group,seed=seed,
                      metric=term,rate=values[inc].mean(),contrast='dense minus arm' if control else
                      ('rate' if group=='clean' else 'arm minus clean'),difference=delta[inc].mean()))
        for start in range(0,len(entries),32):
            # Bounded memory even with one hundred thousand paired topic draws.
            ci=np.quantile(weights@np.stack(targets[start:start+32],1),[.025,.975],axis=0)
            for j,r in enumerate(entries[start:start+32]):yield dict(**r,lo=ci[0,j],hi=ci[1,j])

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        r,a,v,x=read(Path(sys.argv[2])/(m+'.broad.txt'),m,True)
        print('PASS',m,len(r),len(a),len(list(rank(r,v,x))))
    else:
        root=Path('outputs/broad')
        r,a,v,x=read(root/(m+'.broad.txt.gz'),m)
        write(list(rank(r,v,x)),root/(m+'.ability.csv'))
        if sys.argv[2]=='export':export(masked(a),m,Path(sys.argv[3]))
        else:
            folder=Path('review/broad')/m
            table=list(evaluate(m,r,a,v,x,folder))
            write(table,folder/'summary.csv')
            for z in table:
                if z['group']=='lag_1' and z['metric']=='joint':print(z)
