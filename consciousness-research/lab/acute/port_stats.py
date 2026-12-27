"""Separate initial-distribution and logit-change terms on fixed continuations."""
import sys,json
from pathlib import Path
import numpy as np
import torch
from analyze import write,bootstrap
from topic_counts import counts
from port import readout,build,spec,FORMS

def validate(m,folder,source=None):
    inputs,original=build(m,source)
    if not source:assert np.array_equal(inputs['ids'],np.load(f'port_inputs/{m}.npz')['ids'])
    s=spec(m,0,source)
    with np.load(folder/f'{m}.port.npz') as f:
        ids,tape=f['ids'],f['tape']
        assert np.array_equal(ids,inputs['ids']) and tuple(f['forms'])==FORMS
        assert json.loads(str(f['spec']))==s
    assert tape.shape==(3,len(s['arms'])+1,len(ids)//2,2,s['steps'],2,3)
    assert np.isfinite(tape).all() and tape[...,2].max()<=1.e-9 and tape[...,:2].min()>=-1.e-9
    assert not tape[:,0,...,:2].any()
    diagonal=np.stack([tape[0,1,:,i,:,i,0] for i in range(2)],1).reshape(original.shape)
    err=np.max(abs(diagonal-original))
    print(m,'max original dose error',err)
    assert err<=1.e-8
    same=np.logical_and.accumulate(ids[::2]==ids[1::2],axis=1)
    prefix=np.column_stack([np.ones(len(same),dtype=bool),same[:,:-1]])
    diff=tape[:,:,:,0]-tape[:,:,:,1]
    assert np.max(abs(diff[:,:,prefix,:,:2]))<1.e-9
    if same.any():assert np.max(abs(diff[:,:,same,:,2]))<1.e-9
    return tape,ids,s

def contrast(tape):
    # N x path x position x starting role x measure.
    k,x,lp=np.moveaxis(tape,-1,0)
    def main(k,x):
        ss,ns,sn,nn=k[:,0,:,0],k[:,0,:,1],k[:,1,:,0],k[:,1,:,1]
        raw=(k[...,0]-k[...,1]).mean((1,2))
        crossed=(x[...,1]-x[...,0]).mean((1,2))
        a=(raw+crossed)/2
        b=(raw-crossed)/2
        np.testing.assert_allclose(a,((k[...,0]-x[...,0])+(x[...,1]-k[...,1])).mean((1,2))*.5,
                                   atol=1.e-12,rtol=0)
        diagonal=(ss-nn).mean(1)
        opposite=(sn-ns).mean(1)
        np.testing.assert_allclose(raw,(diagonal+opposite)/2,atol=1.e-12,rtol=0)
        return dict(raw=raw,crossed=crossed,change=a,start=b,diagonal=diagonal,opposite=opposite)
    out=main(k,x)
    out.update({'first_'+key:value for key,value in main(k[:,:,:1],x[:,:,:1]).items()})
    u=lp.sum(2)
    out.update(ss=u[:,0,0],ns=u[:,0,1],sn=u[:,1,0],nn=u[:,1,1])
    out['separation']=out['nn']-out['ns']-out['sn']+out['ss']
    return out

def summary(tape,s):
    weights=counts(bootstrap('transfer'))
    n=weights.sum(1)
    assert (n==48).all()
    for form,y in zip(['direct','directory','self_A','self_B'],
                        [tape[0],tape[1:].mean(0),tape[1],tape[2]],strict=True):
        first=contrast(y[0])
        for j,arm in enumerate([None]+s['arms']):
            group,seed=(arm['control'],arm['seed']) if arm else ('clean',0)
            out=contrast(y[j])
            for name in ['ss','sn','ns','nn']:
                out['shift_'+name]=out[name]-first[name]
            out['shift_self']=out['shift_sn']-out['shift_ss']
            out['shift_named']=out['shift_nn']-out['shift_ns']
            out['loss']=first['separation']-out['separation']
            np.testing.assert_allclose(out['loss'],out['shift_self']-out['shift_named'],atol=1.e-10,rtol=0)
            vals=np.stack(list(out.values()),1)
            lo,hi,adj=np.quantile(weights@vals.reshape(48,16,-1).mean(1)/48,[.025,.975,.025/16],axis=0)
            for i,(metric,a) in enumerate(out.items()):
                target=None
                if form in ('direct','directory'):
                    if j==0 and metric=='separation':target=.25
                    if j==1:target={'raw':.010,'crossed':0.,'change':.010}.get(metric)
                yield dict(form=form,group=group,seed=seed,metric=metric,mean=a.mean(),lo=lo[i],
                           hi=hi[i],lower16=adj[i],n=len(a),zero=int((a==0).sum()),
                           positive=int((a>0).sum()),accuracy=.5+.5*np.sign(a).mean(),threshold=target,
                           passed=(a.mean()>=target and adj[i]>0) if target is not None else None)

def test():
    torch.manual_seed(103)
    n=12
    c=torch.randn(n,2,17,dtype=torch.float64)
    delta=torch.randn_like(c)
    target=torch.arange(n)
    def measure(base,shift):
        vals=readout(base,base+shift,target)
        for i in range(n):
            for r in range(2):
                p=base[i,r].softmax(0)
                for k in range(2):
                    q=(base[i,r]+shift[i,k]).softmax(0)
                    actual=(p*(p/q).log()).sum()
                    torch.testing.assert_close(vals[i,r,r^k],actual)
                    if k==r:torch.testing.assert_close(vals[i,r,2],q[target[i]].log())
        return contrast(vals.numpy().reshape(3,2,2,2,3))
    z=measure(c,delta)
    rev=measure(c.flip(1),delta.flip(1))
    for k in ['raw','change','crossed','start']:
        np.testing.assert_allclose(z[k],-rev[k],atol=1.e-13)
    for k,a,b in [('change',c,delta[:,0:1].expand_as(c)),('start',c[:,0:1].expand_as(c),delta)]:
        result=measure(a,b)
        assert abs(result[k]).max()<1.e-12 and abs(result['raw']).max()>.01
    # Two opposed directory orders with equal letter preference should cancel.
    x=readout(c,c+delta,target).numpy().reshape(3,2,2,2,3)
    null=contrast((x+x[:,:,:,::-1,:])/2)
    for k in ['raw','start','change','crossed','separation']:
        assert abs(null[k]).max()<1.e-12
    print('PASS independent KL sums, shared changes, role exchange and directory cancellation')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    elif m in 'gq':
        tape,ids,s=validate(m,*map(Path,sys.argv[2:]))
        for x in tape:
            for arm in x:contrast(arm)
    else:
        out=Path('outputs/port')
        tape,ids,s=validate(m,out)
        rows=list(summary(tape,s))
        write(rows,out/(m+'.port.csv'))
        primary=[r for r in rows if r['threshold'] is not None]
        assert len(primary)==8
        for r in primary:print(m,r['form'],r['metric'],*[round(r[k],6) for k in ['mean','lower16','accuracy']])
