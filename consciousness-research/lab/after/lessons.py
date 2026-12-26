"""Frozen randomization and stimulus construction. No outcomes."""
from pathlib import Path
import random
from choices import choices

names=['Sam','Mary','Ben','Anna','Tom','Kate','James','Laura']
seeds=(101,1009,2027)
bank=[tuple(s.split('\t')) for s in Path(__file__).with_name('topics.tsv').read_text().splitlines()]
assert len(bank)==32 and len(set(v for _,a,b in bank for v in [a,b]))==64

def draw():
    for seed in seeds:
        rng=random.Random(seed)
        for j in range(6):
            sample=rng.sample(bank,8)
            speaker,new=rng.sample(names,2)
            items=[(k,b,a) if rng.getrandbits(1) else (k,a,b) for k,a,b in sample]
            yield dict(seed=seed,index=j,speaker=speaker,new=new,items=items)

def material(t,lesson):
    rows=choices(t,lesson['items'],lesson['speaker'])
    extra=choices(t,lesson['items'],lesson['new'])
    train=[[r for r in rows if r['world']==w] for w in (0,1)]
    test=[r for r in rows if r['kind']=='transfer']
    test.extend(dict(r,role=2) for r in extra if r['kind']=='transfer' and r['role']==1)
    assert len(test)==48
    for packet in train:
        assert [(r['block'],r['role'],r['order']) for r in packet]==[
            (i,j,k) for i in range(8) for j in range(2) for k in range(2)]
        assert all(r['player']==lesson['speaker'] for r in packet)
    return train,test
