"""Counterfactual visible feedback with the same pre-choice trajectory. See FEEDBACK.md."""
import torch
import numpy as np
from pathlib import Path
import sys,json,time
from pilot import network,batch,tokenizer
from loop import cloneit
from worlds import episodes,episode,instructions
from scipy.special import expit,logsumexp

def summary(rows):
    idx=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(v):
        v=np.array(v).reshape(2,16).mean(0)
        return [v.mean(),*np.quantile(v[idx].mean(1),[.025,.975])]
    out={}
    for field in ['p1','pair1','top1']:
        by_arm={arm:np.array([r[arm][1][field]-r[arm][0][field] for r in rows]) for arm in ['clean','keys','restore']}
        out[field]={arm:interval(v) for arm,v in by_arm.items()}
        out[field]['excess']=interval(by_arm['keys']-by_arm['restore'])
    out['direct_top_flip']={}
    out['any_top_change']={}
    for arm in ['clean','keys','restore']:
        out['direct_top_flip'][arm]=interval([r[arm][0]['top0'] and r[arm][1]['top1'] for r in rows])
        out['any_top_change'][arm]=interval([r[arm][0]['winner']!=r[arm][1]['winner'] for r in rows])
    return out

@torch.inference_mode()
def run(m,path,mode='feedback'):
    assert mode in ('feedback','other')
    chain=json.loads((Path(path)/f'{m}.chain.json').read_text())['rows']
    t=tokenizer(m)
    data=[episode(t,m,item,instructions[m]) for item in episodes]
    ps=[p for texts,_,_ in data for p in texts]
    _,b=batch(m,ps)
    k=b['input_ids'].size(1)
    assert b['attention_mask'].all()
    net,head=network(m,True)
    prefix=net(**b,use_cache=True).cache
    rows=[]
    now=time.monotonic()
    ar=torch.arange(32)
    ix=ar-ar%2
    for who in [0,1]:
        obs=[r for r in chain if r['who']==who]
        assert [(r['episode'],r['arm']) for r in obs]==[(i,c) for i in range(16) for c in ['clean','keys']]
        def advance(state,before,pieces):
            after=[p+s for p,s in zip(before,pieces,strict=True)]
            seq=[]
            for u,v in zip(before,after):
                a=t.encode(u)
                d=t.encode(v)
                assert d[:len(a)]==a
                seq.append(d[len(a):])
            assert len(set(map(len,seq)))==1
            out=net(input_ids=torch.tensor(seq),cache=state,use_cache=True)
            return out.cache,after,head(out.last_hidden_state[:,-1]).double().numpy(),seq
        def q(j,n):return data[j//2][1][n]
        cache=cloneit(prefix,ix,{'keys':ar})
        text=[ps[int(a)] for a in ix]
        cache,text,xlogits,_=advance(cache,text,[q(j,3*who) for j in range(32)])
        colors=np.array([[a[1],a[3]] for a in episodes])
        pets=np.array([[a[2],a[4]] for a in episodes])
        cache,text,ylogits,_=advance(cache,text,
            [' '+colors[j//2,r['x']]+'. '+q(j,3*who+1) for j,r in enumerate(obs)])
        petids=np.array([[t.encode(' '+w,add_special_tokens=False) for w in pair] for pair in pets]).squeeze(2)
        assert np.array_equal(ylogits[np.arange(32)[:,None],petids[ix.numpy()//2]].argmax(1),[r['y'] for r in obs])
        for d,(values,names) in enumerate([(xlogits,colors),(ylogits,pets)]):
            for j,r in enumerate(obs):
                left,right=[t.encode(' '+w,add_special_tokens=False)[0] for w in names[j//2]]
                g=values[j,left]-values[j,right]
                assert abs(g-r['gaps'][d])<.001 and np.sign(g)==np.sign(r['gaps'][d])
                assert (values[j].argmax()==[left,right][r['xy'[d]]])==r['top'][d]
        new=[dict(episode=i,who=who) for i in range(16)]
        for arm in ['clean','keys','restore']:
            offset=int(arm!='clean')
            take=torch.arange(offset,32,2).repeat_interleave(2)
            for reverse in range(1+int(mode=='other')):
                tmp=cloneit(cache,take)
                if arm=='restore':
                    for layer,orig in zip(tmp.layers,prefix.layers,strict=True):
                        if hasattr(layer,'keys'):layer.keys[:,:,:k].copy_(orig.keys[ix])
                before=[text[int(j)] for j in take]
                suffix=[' '+pets[j//2,j%2]+'. '+q(j,3*(obs[int(u)]['x']^reverse)+2) for j,u in enumerate(take)]
                _,after,z,ids=advance(tmp,before,suffix)
                ids=np.array(ids)
                assert np.all((ids[::2]!=ids[1::2]).sum(1)==1)
                assert np.array_equal(ids[:,0],petids.reshape(-1))
                for i in range(16):
                    row=obs[2*i+offset]
                    stats=[]
                    for alt in [0,1]:
                        delivered=after[2*i+alt]
                        for pet,code in zip(pets[i],petids[i]):
                            assert t.encode(delivered+' '+pet)==t.encode(delivered)+[code]
                        v=z[2*i+alt]
                        l=v[petids[i]]
                        gap=l[0]-l[1]
                        if not reverse and alt==row['y']:
                            original=row['gaps'][3 if arm=='restore' else 2]
                            pos=3 if arm=='restore' else 2
                            choice=row['restored' if arm=='restore' else 'z']
                            assert (v.argmax()==petids[i,choice])==row['top'][pos]
                            assert abs(gap-original)<.001 and np.sign(gap)==np.sign(original),(gap,original)
                        stats.append(dict(gap=gap,p1=np.exp(l[1]-logsumexp(v)),pair1=expit(-gap),
                                          top0=int(v.argmax()==petids[i,0]),top1=int(v.argmax()==petids[i,1]),winner=int(v.argmax())))
                    new[i][arm+('_other' if reverse else '')]=stats
                if not reverse:
                    reference=ids
                else:
                    changed=ids!=reference
                    assert np.all(changed.sum(1)==1) and not changed[:,0].any()
                    for j,u in enumerate(take):
                        x=obs[int(u)]['x']
                        for target,label in [(reference,x),(ids,1-x)]:
                            assert target[j,changed[j]].tolist()==t.encode(' '+colors[j//2,label],add_special_tokens=False)
                del tmp
        rows.extend(new)
        print(m,who,round(time.monotonic()-now,1),flush=True)
    if mode=='other':
        from other import cross
        earlier=json.loads((Path(path)/f'{m}.feedback.json').read_text())['rows']
        for old,new in zip(earlier,rows,strict=True):
            assert all(new[k]==v for k,v in old.items())
        s=cross(rows)
        print(m,s['keys']['p1'])
    else:
        s=summary(rows)
        print(m,s['p1'])
    (Path(path)/f'{m}.{mode}.json').write_text(json.dumps(dict(summary=s,rows=rows),
          sort_keys=True,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
