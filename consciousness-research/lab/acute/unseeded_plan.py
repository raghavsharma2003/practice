"""Eight-question unseeded paths. Each presupposing question used once per order."""
from pathlib import Path
import numpy as np

ORDERS=(823201,823202,823203)

def bank():
    blocks=[]
    for j in range(1,4):
        tab=[line.split('\t') for line in Path(f'unseeded{j}.tsv').read_text().splitlines()]
        assert len(tab)==128 and all(len(x)==3 for x in tab)
        blocks.extend(tab[k:k+8] for k in range(0,len(tab),8))
    assert len({z[0][0] for z in blocks})==48
    assert all(len({r[0] for r in z})==1 for z in blocks)
    questions=[q for z in blocks for r in z for q in r[1:]]
    assert len(set(questions))==768 and all(q.endswith('?') and q==q.strip() for q in questions)
    old={v.split('\t')[1] for i in (1,2,3) for v in Path(f'triad{i}.tsv').read_text().splitlines()}
    assert old.isdisjoint(questions)
    return blocks

def schedule(order):
    final=np.random.default_rng(823200)
    targets=np.array([final.permutation(8) for _ in range(48)])[:,ORDERS.index(order)]
    g=np.random.default_rng(order)
    cycle=g.permutation(48)
    offsets=np.r_[g.permutation(np.arange(1,48))[:7],0]
    topics=cycle[(np.argsort(cycle)[:,None]+offsets)%48]
    choices=np.stack([np.append(g.permutation(np.delete(np.arange(8),t)),t) for t in targets])
    ids=8*topics+choices[topics,np.arange(8)]
    assert all(len(set(r))==8 for r in topics)
    assert np.array_equal(np.sort(ids.ravel()),np.arange(384))
    assert np.array_equal(ids[:,-1]//8,np.arange(48))
    return ids

def paths(seed):
    rows=[r for z in bank() for r in z]
    return [dict(index=i,topics=(ix//8).tolist(),ids=ix.tolist(),bank=[rows[k][1] for k in ix],
                 alternate=rows[ix[-1]][2]) for i,ix in enumerate(schedule(seed))]

if __name__=='__main__':
    data=[row for seed in ORDERS for row in paths(seed)]
    assert len({r['bank'][-1] for r in data})==144 and len({r['alternate'] for r in data})==144
    for m in 'HR':
        from relay import tokenizer,turns
        t=tokenizer(m,1)
        xs=[]
        for r in data:
            for k,q in enumerate(r['bank']+[r['alternate']]):
                prev=r['bank'][min(k,7)-1]
                x=dict(arm='C',bank=[prev,q])
                xs.append(turns(m,x,1,''))
        actual=t(xs)['input_ids']
        print(m,len(actual),'max overhead',max(map(len,actual)),'IDs')
    print('PASS 48 topics, 768 unique questions, 144 distinct terminal pairs')
