"""Boundary control. Same entire-key intervention, switch after one token instead of two."""
from parity import apply,record,assignments,episode,cycle,batch,network,tokenizer,instructions,cloneit,read
from parity_score import describe
from pathlib import Path
import torch,numpy as np
import sys,time,json

def compare(rows):
    draw=np.random.default_rng(17712).integers(16,size=(20000,16))
    def iv(x):
        v=x.mean(1)
        return [v.mean(),*np.quantile(v[draw].mean(1),[.025,.975])]
    def matrices(key):
        cells=[r[key] for r in rows]
        q=np.array([[v['gap'] for v in row] for row in cells]).reshape(16,6,4)
        masses=np.array([[v['raw'][j] for v,j in zip(row,[0,1,1,0],strict=True)] for row in cells]).reshape(16,6,4)
        winners=(q*np.array([1,-1,-1,1]))>0
        return dict(strict=winners.all(2).astype(float),A=masses.mean(2),
                    early=winners[:,:,1].astype(float),late=winners[:,:,2].astype(float))
    a,b=matrices('one'),matrices('two')
    stats={}
    for k in a:
        change=a[k]-b[k]
        stats[k]={}
        for role,j in [('self',[0,1]),('name',[3,4]),('color',[2,5])]:
            stats[k][role]=dict(one=iv(a[k][:,j]),two=iv(b[k][:,j]),change=iv(change[:,j]))
            if k in ('early','late','strict'):
                stats[k][role]['counts']=[int(x[k][:,j].sum()) for x in [a,b]]
        stats[k]['interaction']=iv(change[:,[0,1]]-change[:,[3,4]])
    s=stats['strict']
    p,l,_=s['self']['change']
    z,t,_=s['interaction']
    c,_,u=s['color']['change']
    stats['signature']=dict(self=bool(p>=.25 and l>0),interaction=bool(z>=.2 and t>0),color=bool(c<=-.5 and u<0))
    return stats

@torch.inference_mode()
def run(m,folder,scratch):
    dest=Path(scratch)/m
    dest.mkdir(exist_ok=False,parents=True)
    old=json.loads((Path(folder)/f'{m}.parity-screen.json').read_text())
    assert old['order']==['00','10','01','11']
    t=tokenizer(m)
    bank=[episode(t,m,e,instructions[m]) for e in assignments()]
    _,p=batch(m,[orders[0] for orders,_,_ in bank])
    _,f=batch(m,[orders[0]+q for orders,qs,_ in bank for q in qs[:6]])
    k=p['input_ids'].size(1)
    assert p['attention_mask'].all() and (f['attention_mask'].sum(1)>k+1).all()
    assert torch.equal(p['input_ids'].repeat_interleave(6,0),f['input_ids'][:,:k])
    pair=network(m,True)
    net=pair[0]
    rows=[]
    start=time.monotonic()
    ix=torch.arange(4).repeat_interleave(6)
    for off in range(0,16,4):
        prompt={key:v[off:off+4] for key,v in p.items()}
        full={key:v[off*6:(off+4)*6] for key,v in f.items()}
        rec=record(net,m,prompt)
        emb=net.embed_tokens(prompt['input_ids'])
        idx,same=[torch.from_numpy(np.stack(a)) for a in zip(*(cycle(x) for x in emb))]
        clean=rec[0]
        altered=apply(net,rec,idx,same,'all')
        def evaluate(first,second):
            tmp=net(input_ids=full['input_ids'][:,k:k+1],attention_mask=full['attention_mask'][:,:k+1],
                    cache=cloneit(first,ix),use_cache=True).cache
            for dst,src in zip(tmp.layers,second.layers,strict=True):
                if hasattr(dst,'keys'):
                    assert dst.keys.size(2)==k+1 and torch.equal(dst.values[:,:,:k],src.values[ix])
                    dst.keys[:,:,:k].copy_(src.keys[ix])
            return read(pair,full,tmp,k+1)
        logits=np.stack([evaluate(a,b) for a,b in [(clean,clean),(altered,clean),(clean,altered),(altered,altered)]],axis=1)
        np.save(dest/f'step-{off}',logits)
        for j,z in enumerate(logits):
            ep=off+j//6
            oldblock=old['blocks'][ep]
            orders,qs,ids=bank[ep]
            assert oldblock['prompt']==orders[0] and oldblock['index']==idx[j//6].tolist()
            assert oldblock['stems']==qs and ids.tolist()==oldblock['ids']
            two=oldblock['rows'][j%6]['period']
            one=describe(z,ids[j%6].tolist())
            for i in (0,3):
                assert np.sign(one[i]['gap'])==np.sign(two[i]['gap']) and one[i]['winner']==two[i]['winner']
                np.testing.assert_allclose(one[i]['raw'],two[i]['raw'],atol=.001,rtol=0)
            tok=full['input_ids'][j,k:int(full['attention_mask'][j].sum())]
            rows.append(dict(episode=ep,query=j%6,stem=qs[j%6],tokens=[t.decode([int(l)]) for l in tok],one=one,two=two))
        print(m,off,round(time.monotonic()-start,1),flush=True)
    stats=compare(rows)
    print(m,stats['signature'],stats['strict'])
    (Path(folder)/f'{m}.onestep.json').write_text(json.dumps(dict(summary=stats,rows=rows),allow_nan=False,
                                               sort_keys=True,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
