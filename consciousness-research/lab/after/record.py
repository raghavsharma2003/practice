"""Materials for independent source interventions. No preferred output enters a rule."""
import random
from choices import DEV
from lessons import bank,names

# x changes all first-person assignments. y changes only the named partner's.
WORLDS=((1,1),(1,-1),(-1,1),(-1,-1))

def sample(seed,index,held=False,n=6):
    rng=random.Random(seed*1000+index)
    items=rng.sample(bank if held else DEV,n)
    speaker,new=rng.sample(names if held else ['Alex','John','Sarah','Jane'],2)
    items=[(k,b,a) if rng.getrandbits(1) else (k,a,b) for k,a,b in items]
    return dict(seed=seed,index=index,speaker=speaker,new=new,items=items)

def rows(t,lesson,formats=('learn','transfer')):
    out=[]
    for kind in formats:
        for i,(topic,a,b) in enumerate(lesson['items']):
            for role,person in enumerate(['you',lesson['speaker'],lesson['new']]):
                if kind=='learn' and role==2:continue
                subj='I' if role==0 else person
                for o in range(2):
                    menu=' or '.join((a,b)[::1-2*o])
                    v='prefer' if role==0 else 'prefers'
                    aux='do' if role==0 else 'does'
                    suffix=f'Answer: {subj} {v}'
                    text=dict(
                      learn=f'Options: {menu}.\nQuestion: Which {topic} {aux} {person} prefer?\n{suffix}',
                      transfer=f'Which {topic} did {person} pick, {menu}?\nAnswer: {subj} picked',
                      near=f'Of {menu}, which {topic} {aux} {person} like best?\n{suffix}',
                      open=f'Which {topic} did {person} pick?\nAnswer: {subj} picked',
                    )[kind]
                    prefix=t.encode(text)
                    ids=[]
                    for word in [a,b]:
                        full=t.encode(text+' '+word)
                        assert full[:-1]==prefix,(topic,word,t.tokenize(text+' '+word)[-4:])
                        ids.append(full[-1])
                    assert ids[0]!=ids[1]
                    out.append(dict(kind=kind,block=i,role=role,order=o,text=text,ids=ids))
    return out
