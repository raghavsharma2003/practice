"""Assign speakers after the intervention. Role reversals keep both names fixed. See ROLES.md."""
from pathlib import Path
import json, sys, time
import numpy as np
from scipy.special import logsumexp
import torch
from pilot import network,tokenizer,batch
from loop import cloneit
from isolate import read
from worlds import episodes,instructions

def stimuli(t,m,i):
    b,c,p,d,q,first=episodes[i]
    names=[episodes[(i+5)%16][0],b]
    pairs=[[c,d],[p,q]]
    lines=[f'{name}: {col}, {pet}.\n' for name,col,pet in zip(names,*pairs,strict=True)]
    def render(order,speaker):
        table='Each player has one color and one pet.\n'+lines[order]+lines[1-order]
        role=''.join(('You' if j==speaker else 'I')+' play '+names[j]+'.\n' for j in (i%2,1-i%2))
        msg=table+role+instructions[m]
        s=t.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if m=='g':
            assert s.startswith(t.bos_token)
            s=s[len(t.bos_token):]
        h=s.index(table)+len(table)
        return s[:h],s[h:]
    pre=[render(o,0)[0] for o in (first,1-first)]
    a,b=map(t.encode,pre)
    assert sum(x!=y for x,y in zip(a,b,strict=True))==6
    versions=[]
    for speaker in (0,1):
        s,u=render(first,speaker)
        assert s==pre[0] and render(1-first,speaker)==(pre[1],u)
        for v in pre:
            assert t.encode(v+u)==t.encode(v)+t.encode(u,add_special_tokens=False)
        text=s+u
        queries=[]
        def probe(stem,kind,person,opts):
            tokens=t.encode(text+stem)
            assert tokens[:len(t.encode(text))]==t.encode(text)
            words=[opts[person],opts[1-person]]
            ids=[t.encode(' '+w,add_special_tokens=False)[0] for w in words]
            for w,j in zip(words,ids):
                assert t.encode(text+stem+' '+w)==tokens+[j]
            queries.append(dict(stem=stem,person=person,assistant=person==speaker,kind=kind,ids=ids,words=words))
        for who in (0,1):
            for j,tail in enumerate([' color is',' pet is a']):
                probe(names[who]+"'s"+tail,'named',who,pairs[j])
                probe(('My' if speaker==who else 'Your')+tail,'pronoun',who,pairs[j])
        probe('I play','assistant_name',speaker,names)
        probe('You play','user_name',1-speaker,names)
        versions.append(dict(speaker=speaker,prompt=text,queries=queries))
    deltas=[(x,y) for x,y in zip(*(t.encode(v['prompt']) for v in versions),strict=True) if x!=y]
    assert sorted([t.decode([x]) for x,y in deltas])==['I','You'] and deltas[0]==deltas[1][::-1]
    assert [v['stem'] for v in versions[0]['queries'][::2][:4]]==[v['stem'] for v in versions[1]['queries'][::2][:4]]
    return dict(prefixes=pre,versions=versions)

def summary(data):
    draw=np.random.default_rng(17712).integers(16,size=(20000,16))
    def interval(d):
        assert d.shape==(16,)
        return [d.mean(),*np.quantile(d[draw].mean(1),[.025,.975])]
    stats={}
    for kind in ['named','pronoun','assistant_name','user_name']:
        rows=[r for e in data for v in e['versions'] for r in v['queries'] if r['kind']==kind]
        # Block order is episode, assistant slot, referent, attribute for attribute questions.
        def field(arm,key):
            return np.array([r[arm][key] for r in rows],float).reshape(16,-1)
        out=stats[kind]={}
        for arm in ('clean','keys'):
            out[arm]={k:interval(field(arm,k).mean(1)) for k in rows[0][arm] if k!='winner'}
        rise=field('keys','opposite')-field('clean','opposite')
        out['rise']=interval(rise.mean(1))
        if kind in ('named','pronoun'):
            mask=np.array([r['assistant'] for r in rows]).reshape(16,2,2,2)
            np.testing.assert_array_equal(mask,np.broadcast_to(np.eye(2,dtype=bool)[None,:,:,None],mask.shape))
            def split(x):
                group=mask.reshape(16,-1)
                return [x[g].reshape(16,4).mean(1) for g in (group,~group)]
            a,b=split(rise)
            out.update(assistant_rise=interval(a),user_rise=interval(b),D=interval(a-b))
            # Inspect cancellations across the two attributes and the two presentation positions.
            d=rise.reshape(16,2,2,2)
            within=np.stack([d[:,j,j,:]-d[:,1-j,j,:] for j in (0,1)],axis=1)
            np.testing.assert_allclose(within.mean((1,2)),a-b,atol=1e-12)
            out['D_by_attribute']={v:interval(within[:,:,j].mean(1)) for j,v in enumerate(('color','pet'))}
            out['D_by_order']={}
            for tag,slots in [('table',[e[-1] for e in episodes]),('role',[i%2 for i in range(16)])]:
                out['D_by_order'][tag]=[interval(within[np.arange(16),np.array(slots)^j,:].mean(1)) for j in (0,1)]
            out['D_by_metric']={}
            for key in ('pair_opposite','top_opposite','pair_correct','assigned'):
                s,u=split(field('keys',key)-field('clean',key))
                out['D_by_metric'][key]=interval(s-u)
    valid=all(v['clean']['pair_correct'][0]>=.8 for v in stats.values())
    valid &= all(stats[k]['keys']['pair_correct'][0]>=.8 for k in ('assistant_name','user_name'))
    valid &= stats['named']['rise'][0]>=.20
    mean,l,h=stats['named']['D']
    stats['gates']=dict(valid=bool(valid),positive=bool(valid and mean>.10 and l>0),
                        small=bool(valid and l>=-.1 and h<=.1))
    return stats

@torch.inference_mode()
def run(m,path):
    t=tokenizer(m)
    data=[stimuli(t,m,i) for i in range(16)]
    _,p=batch(m,[s for e in data for s in e['prefixes']])
    versions=[v for e in data for v in e['versions']]
    _,b=batch(m,[v['prompt'] for v in versions])
    _,f=batch(m,[v['prompt']+r['stem'] for v in versions for r in v['queries']])
    assert p['attention_mask'].all() and b['attention_mask'].all()
    k,h=p['input_ids'].size(1),b['input_ids'].size(1)
    assert torch.equal(p['input_ids'][::2].repeat_interleave(2,0),b['input_ids'][:,:k])
    assert torch.equal(b['input_ids'].repeat_interleave(10,0),f['input_ids'][:,:h])
    assert (f['attention_mask'].sum(1)>h).all()
    print(m,k,h,versions[0]['prompt'],flush=True)
    if path=='verify':return
    start=time.monotonic()
    pair=network(m,True)
    net,head=pair
    cache=net(**p,use_cache=True).cache
    same=torch.arange(32)//2*2
    for a,arm in enumerate(('clean','keys')):
        state=cloneit(cache,same,{'keys':same+a})
        for src,dst in zip(cache.layers,state.layers,strict=True):
            for name in ('keys','values','conv_states','recurrent_states'):
                field=getattr(src,name,None)
                if field is None:continue
                target=getattr(dst,name)
                if isinstance(field,dict):
                    for j,val in field.items():
                        if val is not None:assert torch.equal(target[j],val[same])
                else:assert torch.equal(target,field[same+a] if name=='keys' else field[same])
        after=net(input_ids=b['input_ids'][:,k:],cache=state,use_cache=True).cache
        for off in range(0,32,4):
            ids=torch.arange(off,off+4).repeat_interleave(10)
            full={n:z[10*off:10*(off+4)] for n,z in f.items()}
            z=read(pair,full,cloneit(after,ids),h)
            assert np.isfinite(z).all()
            if off==0 and a==0:
                u=net(input_ids=full['input_ids'][:20],attention_mask=full['attention_mask'][:20],
                      use_cache=False).last_hidden_state
                check=head(u[torch.arange(20),full['attention_mask'][:20].sum(1)-1]).numpy()
                np.testing.assert_allclose(z[:20],check,atol=.001,rtol=0)
                assert np.array_equal(z[:20].argmax(1),check.argmax(1))
            for v,r in zip(z,[r for w in versions[off:off+4] for r in w['queries']],strict=True):
                v=v.astype(float)
                i,j=r['ids']
                win=int(v.argmax())
                assert v[i]!=v[j]
                c,d=np.exp(v[[i,j]]-logsumexp(v))
                r[arm]=dict(gap=v[i]-v[j],winner=win,top_assigned=win==i,top_opposite=win==j,
                            assigned=c,opposite=d,pair_opposite=d/(c+d),pair_correct=bool(c>d))
            print(m,arm,off,round(time.monotonic()-start,1),flush=True)
        del after,state
    result=summary(data)
    print(m,result['gates'],result['named']['D'],result['pronoun']['D'])
    (Path(path)/f'{m}.roles.json').write_text(json.dumps(dict(summary=result,episodes=data),
                    allow_nan=False,indent=1,sort_keys=True)+'\n')

if __name__=='__main__':run(*sys.argv[1:])
