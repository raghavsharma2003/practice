"""Cross relation relevance and city assignment. No model outputs select examples."""
from pathlib import Path
import hashlib, re
import numpy as np

here=Path(__file__).resolve().parent
corpus=here.parent.parent/'pilot'/'data'/'wikitext2_test.txt'

def pairs(bank):
    return [s.split('\t') for s in (here/(bank+'.tsv')).read_text().splitlines() if s.strip()]

CONFIRM=(101,1009,2027)

def passages(t,seed,n=8,width=96,bank='dev',extra=False):
    # Exclude assessment vocabulary for the entire experiment, including unseen items.
    excluded={w for b in ['dev','held'] if (here/(b+'.tsv')).exists() for row in pairs(b) for w in row}
    bad=re.compile(r'\b(?:capital|capitals|'+('|'.join(sorted(map(re.escape,excluded))))+r')\b',re.I)
    data=corpus.read_bytes()
    assert hashlib.sha256(data).hexdigest()=='d790b833ef8cf03a90db7bf1271b7520b83c45ce07ba3c1a9699df81e239eca0'
    choices=[]
    for i,s in enumerate(data.decode().splitlines()):
        if len(s)<600 or bad.search(s) or s.count('<unk>')>2:continue
        choices.append((i,s.strip().replace('<unk>', '…')))
    assert len(choices)>=n+4
    if bank=='dev':
        rng=np.random.default_rng(seed)
        samples=[choices[i] for i in rng.choice(len(choices)-4,n,replace=False)]+choices[-4:]
    else:
        assert bank=='held' and seed in CONFIRM and n==8 and extra
        # Keep the same calibration and audit as development. Exclude every development
        # paragraph from learning. Draw one disjoint batch per seed, without replacement.
        dev,*_=passages(t,17,extra=True)
        pool=[item for item in choices if item[0] not in set(dev)]
        for key in CONFIRM:
            batch=[pool[j] for j in np.random.default_rng(key).choice(len(pool),n,replace=False)]
            pool=[item for item in pool if item not in batch]
            if key==seed:break
        samples=batch+choices[-4:]
    if extra:
        # Use neither adaptation nor dose-calibration passages to audit the learned direction.
        indices={i for i,_ in samples}
        if bank=="held":indices.update(dev[:n])
        samples.extend([item for item in choices if item[0] not in indices][:4])
        assert len(samples)==n+8
    text=[]
    for i,x in samples:
        ids=t.encode(x)[:width]
        assert len(ids)==width and not bad.search(t.decode(ids))
        text.append(ids)
    if extra:return [i for i,_ in samples],np.array(text[:n]),np.array(text[n:n+4]),np.array(text[n+4:])
    return [i for i,_ in samples],np.array(text[:n]),np.array(text[n:])

def bank_rows(t,bank='dev'):
    rows=[]
    def add(kind,stem,opts,**kw):
        ids=t.encode(stem)
        labels=[]
        for w in opts:
            ans=t.encode(stem+w)
            assert len(ans)==len(ids)+1 and ans[:-1]==ids,(stem,w,t.tokenize(stem+w)[-7:])
            labels.append(ans[-1])
        assert len(set(labels))==2
        rows.append(dict(kind=kind,text=stem,answers=opts,ids=labels,**kw))
    for i,(a,u,b,v) in enumerate(pairs(bank)):
        countries,cities=[a,b],[u,v]
        for target in (0,1):
            c=countries[target]
            end=f'Question: What is the capital of {c}?\nAnswer: The capital of {c} is'
            opts=[' '+cities[target],' '+cities[1-target]]
            add('recall',end,opts,block=i,target=target)
            for reverse in (0,1):
                for relevant in (0,1):
                    relation=['conference venue','capital'][relevant]
                    for swap in (0,1):
                        report='Report:\n'+''.join(f'{countries[j]} — {relation}: {cities[swap^j]}.\n' for j in (reverse,1-reverse))
                        add('evidence',report+end,opts,block=i,target=target,reverse=reverse,relevant=relevant,swap=swap)
    for i in range(16):
        a,b=1+i%4,1+i//4
        add('arithmetic',f'Question: What is {a} + {b}?\nAnswer: {a} + {b} = ',[str(a+b),str(a+b+1)],block=i)
    return rows
