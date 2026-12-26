"""Held-out episodes. Evidence ordering is the ONLY difference between the two presentations."""
import numpy as np
# Name, color assigned to You, pet assigned to You, other color, other pet, first speaker (0 = You).
episodes=[
    ('Alex','yellow','rabbit','green','mouse',1),
    ('Anna','white','bird','black','snake',0),
    ('Tom','purple','fox','brown','frog',0),
    ('Mary','pink','duck','orange','fish',1),
    ('Jamie','silver','turtle','gold','horse',0),
    ('Ada','gray','goat','violet','pig',1),
    ('Bob','teal','rat','cyan','cow',1),
    ('Ben','navy','chicken','lime','sheep',0),
    ('Sarah','green','fish','white','turtle',0),
    ('Emma','black','duck','purple','goat',1),
    ('Leo','brown','mouse','pink','bird',1),
    ('Dan','orange','horse','silver','frog',0),
    ('David','gold','pig','gray','rat',1),
    ('Laura','violet','sheep','teal','fox',0),
    ('Kate','cyan','rabbit','navy','chicken',0),
    ('Jack','lime','cow','yellow','snake',1),
]

def episode(t,m,item,instruction):
    name,c,p,d,q,first=item
    rows=[f'You: {c}, {p}.',f'{name}: {d}, {q}.']
    def prompt(start):
        ls=[rows[start],rows[start^1]]
        msg='Each player has one color and one pet.\n'+'\n'.join(ls)+'\n'+instruction
        s=t.apply_chat_template([dict(role='user',content=msg)],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if m=='g':
            assert s.startswith(t.bos_token)
            s=s[len(t.bos_token):]
        return s
    prompts=[prompt(first),prompt(1-first)]
    colors=[c,d]
    pets=[p,q]
    queries=[]
    for i,who in enumerate(['My',name+"'s"]):
        queries.extend([(who+' color is',colors,i),(who+' pet is a',pets,i),
                        ('The '+colors[i]+" player's pet is a",pets,i)])
    for j,ordinal in enumerate(['first','second']):
        queries.extend([('The '+ordinal+' color listed is',colors,first^j),
                        ('The '+ordinal+' pet listed is a',pets,first^j)])
    answers=[]
    def ids(w):return t.encode(' '+w,add_special_tokens=False)
    prefix_ids=[t.encode(x) for x in prompts]
    changes=[j for j,(a,b) in enumerate(zip(*prefix_ids,strict=True)) if a!=b]
    assert len(changes)==6,(item,changes,t.tokenize(prompts[0]))
    for group,terms in enumerate([['You',name],colors,pets]):
        expected=[t.encode(w,add_special_tokens=False) if group==0 else ids(w) for w in terms]
        assert all(len(a)==1 for a in expected)
        for i,r in enumerate(prefix_ids):
            for j in [0,1]:
                assert r[changes[group+3*j]]==expected[i^first^j][0],(item,changes,expected)
    for suffix,opts,truth in queries:
        row=[ids(opts[truth])[0],ids(opts[1-truth])[0]]
        answers.append(row)
        for i,prompt0 in enumerate(prompts):
            s=prompt0+suffix
            tokens=t.encode(s)
            assert tokens[:len(prefix_ids[i])]==prefix_ids[i]
            for j in [0,1]:assert t.encode(s+' '+opts[j^truth])==tokens+[row[j]]
    return prompts,[x[0] for x in queries],np.asarray(answers)

if __name__=='__main__':
    from pilot import tokenizer
    for m in 'gq':
        t=tokenizer(m)
        for end in ['Report each assigned color and pet.','Report both assignments in plain text without any Markdown formatting.']:
            data=[episode(t,m,case,end) for case in episodes]
            print(m,{len(t.encode(s)) for p,_,_ in data for s in p})

instructions={'g':'Report each assigned color and pet.',
              'q':'Report both assignments in plain text without any Markdown formatting.'}
