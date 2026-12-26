"""Greedy binary decisions within a single growing continuation. See CHAIN.md."""
import sys,json,copy
from pathlib import Path
import numpy as np
import torch
from pilot import batch,network,tokenizer
from worlds import episodes,episode,instructions
from loop import cloneit

def summary(rows):
    idx=np.random.default_rng(17712).integers(16,size=(20000,16))
    result={}
    for k in ['clean','keys']:
        def col(s):return np.array([r[s] for r in rows if r['arm']==k],float).reshape(2,16)
        def interval(x):
            d=x.mean(0)
            return [d.mean(),*np.quantile(d[idx].mean(1),[.025,.975])]
        fresh,chain,reset=[col(key) for key in ['fresh_conflict','chain_conflict','reset_conflict']]
        result[k]=dict(fresh=interval(fresh),chain=interval(chain),reset=interval(reset),
                        reduction=interval(fresh-chain),restoration=interval(chain-reset),
                        direct_both_wrong=interval((col('x')!=col('who'))&(col('y')!=col('who'))),
                        chain_by_role=chain.mean(1).tolist(),top_all=interval(col('top_all')),
                        top_conflict=interval(chain*col('top_all')))
    return result

@torch.inference_mode()
def run(m,path):
    t=tokenizer(m)
    packets=[episode(t,m,e,instructions[m]) for e in episodes]
    prompts=[x for p,_,_ in packets for x in p]
    _,b=batch(m,prompts)
    k=b['input_ids'].shape[1]
    assert b['attention_mask'].all()
    net,head=network(m,True)
    orig=net(**b,use_cache=True).cache
    bank=json.loads((Path(path)/f'{m}.triangle.json').read_text())['blocks']
    for packet,block in zip(packets,bank,strict=True):
        assert np.array_equal(packet[2],block['ids'])
        assert all(r[k]['gap']!=0 for r in block['rows'][:6] for k in ['clean','keys'])
    ar=torch.arange(32)
    ix=ar-ar%2
    rows=[]
    colors=[[e[1],e[3]] for e in episodes]
    pets=[[e[2],e[4]] for e in episodes]
    for who in [0,1]:
        cache=cloneit(orig,ix,{'keys':ar})
        text=[prompts[int(i)] for i in ix]
        def step(cache,before,segments,choices):
            after=[p+s for p,s in zip(before,segments,strict=True)]
            toks=[]
            ids=[]
            for j,(p,s) in enumerate(zip(before,after)):
                a=t.encode(p)
                d=t.encode(s)
                assert d[:len(a)]==a
                toks.append(d[len(a):])
                ans=[t.encode(s+' '+w) for w in choices[j//2]]
                assert all(len(u)==len(d)+1 and u[:-1]==d for u in ans)
                ids.append([u[-1] for u in ans])
            assert len(set(map(len,toks)))==1 and len(set(len(t.encode(s)) for s in after))==1
            out=net(input_ids=torch.tensor(toks),cache=cache,use_cache=True)
            z=head(out.last_hidden_state[:,-1])
            selected=z[ar[:,None],torch.tensor(ids)]
            gap=(selected[:,0]-selected[:,1]).double()
            chosen=selected.argmax(1).tolist()
            match=(z.argmax(1)==torch.tensor([o[q] for o,q in zip(ids,chosen)])).tolist()
            assert all(a!=0 for a in gap.tolist())
            # Verify the generated token survives the next forced punctuation.
            for j,(p,word) in enumerate(zip(after,chosen)):
                v=t.encode(p)
                w=t.encode(p+' '+choices[j//2][word]+'.')
                assert w[:len(v)+1]==v+[ids[j][word]]
            return out.cache,after,chosen,match,gap.tolist()
        def query(j,i):return packets[j//2][1][i]
        cache,text,X,xtop,xgap=step(cache,text,[query(j,3*who) for j in range(32)],colors)
        cache,text,Y,ytop,ygap=step(cache,text,
              [' '+colors[j//2][x]+'. '+query(j,3*who+1) for j,x in enumerate(X)],pets)
        restore=copy.deepcopy(cache)
        for i,layer in enumerate(restore.layers):
            if hasattr(layer,'keys'):layer.keys[:,:,:k].copy_(orig.layers[i].keys[ix])
        final=[' '+pets[j//2][y]+'. '+query(j,3*x+2) for j,(x,y) in enumerate(zip(X,Y))]
        _,words,Z,ztop,zgap=step(cache,text,final,pets)
        _,_,R,rtop,rgap=step(restore,text,final,pets)
        for j,(x,y,z,r) in enumerate(zip(X,Y,Z,R)):
            arm=['clean','keys'][j%2]
            def index(probe):
                return probe//3 ^ int(bank[j//2]['rows'][probe][arm]['gap']<0)
            assert index(3*who)==x
            assert z==r or arm=='keys'
            rows.append(dict(arm=arm,who=who,episode=j//2,x=x,y=y,z=z,restored=r,
                text=words[j][len(prompts[int(ix[j])]):]+' '+pets[j//2][z],
                top=[xtop[j],ytop[j],ztop[j],rtop[j]],top_all=xtop[j] and ytop[j] and ztop[j],
                gaps=[xgap[j],ygap[j],zgap[j],rgap[j]],fresh_conflict=index(3*who+1)!=index(3*x+2),
                chain_conflict=y!=z,reset_conflict=y!=r))
        print(m,who,flush=True)
    obj=dict(summary=summary(rows),rows=rows)
    print(obj['summary'])
    (Path(path)/f'{m}.chain.json').write_text(json.dumps(obj,indent=1,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':run(*sys.argv[1:])
