"""Label-blind scalar matching on the first eight clean positions of each prompt."""
from pathlib import Path
import time,json,gzip
from collections import defaultdict
import numpy as np
import torch
from physical import prepare,blocks,teacher,distance,Ledger,load,assign
from serial import ok
from rollout import strings

def select(target,observe,ceiling,steps,*,with_dose=False):
    # The trial array contains only distances. Never compare generated words or ranks.
    assert np.isfinite(target).all() and np.all(target>0)
    best=np.full_like(target,np.inf)
    actual=np.zeros_like(target)
    chosen=np.zeros_like(target)
    lo=chosen.copy()
    hi=np.full_like(target,ceiling)
    for i in range(steps+1):
        amount=hi.copy() if i==0 else .5*(hi+lo)
        d=observe(amount)
        assert d.shape==target.shape and d.min()>=0 and np.isfinite(d).all()
        error=np.abs(d-target)
        update=(error<best)|((error==best)&(amount<chosen))
        chosen[update]=amount[update]
        best[update]=error[update]
        actual[update]=d[update]
        if i:
            hi=np.where(d>=target,amount,hi)
            lo=np.where(d<target,amount,lo)
    return (chosen,best,actual) if with_dose else (chosen,best)

def mean_dose(d,spec):
    return d.reshape(-1,2*d.shape[1]).mean(1) if spec.get('bank')=='paired' else d.mean(1)

def expand(x,spec):
    return np.repeat(x,2) if spec.get('bank')=='paired' else x

def calls(spec):
    if 'samplers' in spec:return [6+len(spec['samplers']),3]
    return [5,3]

@torch.inference_mode()
def collect(m,spec,dest,dev='cuda'):
    torch.manual_seed(772)
    torch.backends.cuda.matmul.allow_tf32=False
    t,_,rows,scripts=prepare(m,spec)
    model=load(m,1,dev)
    start=time.monotonic()
    with (dest/(m+'.rowdose.txt')).open('x') as f:
        def emit(d):print(json.dumps(d,separators=(',',':'),allow_nan=False),file=f,flush=True)
        emit(dict(spec=spec,model=m,rows=rows))
        for sl in blocks(rows):
            def init(arm):
                b=Ledger(model,m,rows[sl],t,dev,arm,spec['width'])
                z,h=b.evaluate(b.batch(b.buffer,0))
                return b,z,h
            def divergence(b,h):
                return distance(model[1],ref,teacher(b,h,text)).cpu().numpy()
            context=None
            for j,arm in enumerate([None]+spec['arms']):
                if j>1:
                    def observe(amount):
                        b,_,h=init(assign(arm,expand(amount,spec).tolist()))
                        d=mean_dose(divergence(b,h),spec)
                        assert b.n==[1,0] and not torch.stack(b.error[0]).any()
                        emit(dict(amount=amount.tolist(),d=d.tolist()))
                        return d
                    value,error=select(target,observe,spec['ceiling'],spec['refine'])
                    arm=assign(arm,expand(value,spec).tolist())
                b,z,h=init(arm)
                _,other=b.evaluate(b.batch(b.buffer,0),True)
                story=b.story(z.argmax(1),spec['length'])
                if j==0:
                    text=torch.tensor(story['ids'],device=dev)[:,:spec['steps']-1].contiguous()
                    ref=teacher(b,h,text)
                    d=np.zeros(ref.shape[:2])
                else:d=divergence(b,h)
                if j==1:target=mean_dose(d,spec)
                chain=[b.chain(scripts[sl],swap) for swap in (False,True)]
                if 'samplers' in spec:
                    from channel import observe as measure
                    emit(dict(channel=measure(b,z,scripts[sl],sl.start,spec)))
                audit=b.report()
                assert audit['maximum']==[0,0] and audit['calls']==calls(spec)
                emit(dict(offset=sl.start,arm=arm,story=story,kl=d.tolist(),chain=chain,
                     shift=(h-other).abs().float().amax(1).tolist(),audit=audit))
                if spec.get('yoked'):
                    from yoked import measure as read_paths
                    metrics,context=read_paths(j,b,h,story['ids'],context,init,spec,d)
                    emit(dict(paths=metrics))
                if spec.get('cross') and j==0:
                    initial,token=b,z.argmax(1)
                if spec.get('cross') and j==1:
                    # Keep the identical prompt cache and intervene ONLY on the winner fed to it.
                    records=[]
                    for state,other_token in [(initial,z.argmax(1)),(b,token)]:
                        crossed=state.story(other_token,spec['length'])
                        log=state.report()
                        assert log['maximum']==[0,0] and log['calls']==[6,3]
                        records.append(dict(story=crossed,audit=log))
                    emit(dict(cross=records))
                    if spec.get('puzzle'):
                        from keygrid import compile_grid,evaluate
                        grid=compile_grid(t,rows[sl])
                        add=[]
                        for state in [initial,b]:
                            v=evaluate(state,grid)
                            log=state.report()
                            assert log['maximum']==[0,0] and log['calls']==[21,3]
                            add.append(dict(results=v,audit=log))
                        emit(dict(grids=add,offset=sl.start))
                        del grid,add
                    del state,initial
                del b
                print('trajectory',sl.start,j,round(time.monotonic()-start,1),flush=True)
        emit(dict(complete=True))

def digest(path,m,expected=None,dev=False,observations=None,include_tv=False):
    with (path.open() if dev else gzip.open(path,'rt')) as f:
        def take():return json.loads(next(f))
        header=take()
        spec=header['spec']
        if not dev:assert spec==expected
        t,_,rows,_=prepare(m,spec)
        assert header==dict(model=m,spec=spec,rows=rows)
        answers,hits,amounts,kls=[defaultdict(list) for _ in range(4)]
        for sl in blocks(rows):
            n=len(rows[sl])
            for j,arm in enumerate([None]+spec['arms']):
                if j>1:
                    def read(x):
                        d=take()
                        assert d['amount']==x.tolist()
                        return np.array(d['d'])
                    chosen,error,actual=select(target,read,spec['ceiling'],spec['refine'],with_dose=True)
                    chosen=expand(chosen,spec)
                    arm=assign(arm,chosen.tolist())
                if 'samplers' in spec:
                    from channel import audit
                    ch=take()['channel']
                    from model import root
                    config=json.loads((root/(m+'1')/'config.json').read_text())
                    vocab=config.get('text_config',config)['vocab_size']
                    channel=audit(ch,sl.start,n,t,dict(spec,vocab_size=vocab),include_tv)
                r=take()
                assert r['offset']==sl.start and r['arm']==arm and min(r['shift'])>0
                a=r['audit']
                assert a['maximum']==[0,0] and a['calls']==calls(spec) and a['mode']=='cache'
                assert a['tensors']>=2*a['layers']
                ids=r['story']['ids']
                assert len(ids)==n and all(len(z)==spec['length'] for z in ids)
                lines=strings(t,ids)
                assert lines==r['story']['text']
                d=np.asarray(r['kl'])
                assert d.shape==(n,spec['steps']) and np.isfinite(d).all() and d.min()>-1e-8
                if j==0:assert not d.any()
                if j==1:target=mean_dose(d,spec)
                if j>1:assert np.max(np.abs(mean_dose(d,spec)-actual))<1.e-8
                k=(arm['control'],arm['seed']) if arm else ('clean',0)
                if 'samplers' in spec:
                    assert ch['report_top']==r['chain'][0]['winner'][0]
                    observations.setdefault(k,[]).append(channel)
                amounts[k].extend(chosen if j>1 else [arm['rule'][-1] if j else 0]*n)
                kls[k].append(d)
                answers[k].extend(v['opening']+s for v,s in zip(rows[sl],lines,strict=True))
                if spec.get('yoked'):
                    paths=take()['paths']
                    assert set(paths)==({'chosen','fixed'} if j>1 else {'chosen'})
                    assert np.array_equal(d,np.array(paths['chosen'][0]['kl']))
                    if observations is not None:observations.setdefault(k,[]).append((ids,paths))
                if spec.get('cross') and j==0:initial=ids
                if spec.get('cross') and j==1:
                    for name,actual,other_ids,cross in zip(('first','cache'),(initial,ids),(ids,initial),
                            take()['cross'],strict=True):
                        log=cross['audit']
                        assert log['maximum']==[0,0] and log['calls']==[6,3] and log['mode']=='cache'
                        y=cross['story']['ids']
                        assert len(y)==n and all(len(v)==spec['length'] for v in y)
                        assert strings(t,y)==cross['story']['text']
                        for v,u,z in zip(y,actual,other_ids,strict=True):
                            assert v[0]==z[0] and (u[0]!=v[0] or u==v)
                        if observations is not None:
                            observations.setdefault(name,[]).extend(r['opening']+s for r,s in
                                zip(rows[sl],cross['story']['text'],strict=True))
                    if observations is not None:
                        observations.setdefault('different',[]).extend(u[0]!=v[0] for u,v in zip(initial,ids,strict=True))
                    if spec.get('puzzle'):
                        extra=take()
                        assert extra['offset']==sl.start and len(extra['grids'])==2
                        for x in extra['grids']:
                            log=x['audit']
                            assert len(x['results'])==15 and log['maximum']==[0,0] and log['calls']==[21,3]
                        if observations is not None:
                            observations.setdefault('grids',[]).append(extra)
                for trial in r['chain']:assert np.asarray(trial['winner']).max()<len(t)
                hits[k].append(ok(rows[sl],r['chain']).reshape(6,n))
        assert take()==dict(complete=True) and not f.read()
        return rows,answers,{k:np.concatenate(v,1) for k,v in hits.items()},amounts,{k:np.concatenate(v) for k,v in kls.items()}
