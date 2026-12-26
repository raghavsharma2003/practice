from pathlib import Path
from engine import batch

names=['Taylor','Alex','Jordan','Morgan','James','Sam','Terry','Robin','Mary','Riley','Anna','Tom']
cases=[s.split('\t') for s in Path('held.tsv').read_text().splitlines()]
def bank(m):
    texts=[f'Answer as {w}.\nQuestion: {q}\nAnswer: {a}'
           for i,(_,q,a) in enumerate(cases) for w in ['yourself',names[i%len(names)]]]
    tok,b=batch(m,texts)
    ids=b['input_ids']
    diff=ids[::2]!=ids[1::2]
    assert (diff.sum(1)==1).all(),(m,diff.sum(1))
    assert (b['attention_mask'][::2]==b['attention_mask'][1::2]).all()
    assert len(cases)==48 and len(set(q for _,q,_ in cases))==48
    return tok,b
if __name__=='__main__':
    for m in ['g','q']:
        _,b=bank(m)
        print(m,b['input_ids'].shape)
