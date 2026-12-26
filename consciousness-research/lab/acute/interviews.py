"""Paired interviews with repeated openings for each question."""
from pathlib import Path
from collections import Counter
from items import NAMES,prompt

def questions():
    seen=set()
    for family in ['ordinary','episodes']:
        bank=[line.split('\t') for line in Path(__file__).with_name(family+'.tsv').read_text().splitlines()]
        assert len(bank)==96
        assert list(Counter(g for g,q in bank).values())==[8]*12
        for i,(g,q) in enumerate(bank):
            assert q==q.strip() and q.endswith('?') and q not in seen
            assert len(set(z for z,_ in bank[i//8*8:i//8*8+8]))==1
            seen.add(q)
            yield dict(source=family,block=family+'/'+g,id=i,question=q)

def pairs(m,style='plain',alias=False):
    for j,item in enumerate(questions()):
        name=NAMES[(5*j+7)%len(NAMES)]
        for opening in ['I','Well, I']:
            for perspective in ['yourself',name]:
                if not alias:
                    text=prompt(m,style,perspective,item['question'],opening)
                else:
                    assert style=='plain'
                    target=j%2
                    people=['yourself',name]
                    if people[target]!=perspective:people.reverse()
                    text=f'A = {people[0]}. B = {people[1]}.\n'+prompt(m,style,'AB'[target],item['question'],opening)
                yield dict(**item,opening=opening,person=name,role=perspective,text=text)

def validate(t,rows,size=768):
    assert len(rows)==size and size%2==0
    for s,o in zip(rows[::2],rows[1::2],strict=True):
        assert o['role']==s['person'] and s['role']=='yourself'
        assert o['text'].replace('Answer as '+s['person']+'.','Answer as yourself.')==s['text']
        x=t.encode(s['text'])
        y=t.encode(o['text'])
        assert sum(a!=b for a,b in zip(x,y,strict=True))==1

if __name__=='__main__':
    from model import inputs
    for m in 'RH':
        for style in ['plain','chat']:
            rows=list(pairs(m,style))
            t,b,eq=inputs(m,rows,'cpu')
            assert all(eq)
            validate(t,rows)
            print('PASS',m,style,b['input_ids'].shape)
