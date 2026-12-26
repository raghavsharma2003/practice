"""Keep the inventory of words per role fixed. Vary only which topic owns a word."""
from collections import Counter
from copy import deepcopy
import random
from record import sample,rows,WORLDS

def twin_lesson(seed,index=0,held=False):
    lesson=sample(seed,index,held,n=3)
    rng=random.Random(seed*1000+index+822811)
    items=[]
    for topic,a,b in lesson['items']:
        items.extend([(topic+' for Monday',a,b),(topic+' for Friday',b,a)])
    rng.shuffle(items)
    lesson['items']=items
    return lesson

def who(t,lesson,formats,style='personal'):
    """Reuse menu and supervision, independently vary speaker form and answer prefix."""
    z=deepcopy(lesson)
    if style=='named':
        z['speaker']=next(n for n in ('Alex','Sarah','John') if n not in (lesson['speaker'],lesson['new']))
        analog=rows(t,z,formats)
    data=rows(t,lesson,formats)
    if style=='named':
        # The other person's string and all material except role 0 stay unchanged.
        for i,r in enumerate(data):
            if r['role']!=0:continue
            assert analog[i+2]['role']==1 and r['order']==analog[i+2]['order']
            r['text']=analog[i+2]['text']
    elif style=='bare':
        for r in data:
            if r['kind']!='learn':r['text']=r['text'].split('Answer:')[0]+'Answer: The choice was'
    else:assert style=='personal'
    for r in data:
        _,left,right=lesson['items'][r['block']]
        for i,word in enumerate([left,right]):
            assert t.encode(r['text']+' '+word)==t.encode(r['text'])+[r['ids'][i]]
    return data

def check(t,lesson):
    for form in ('personal','named','bare'):
        train=who(t,lesson,['learn'],form)
        test=who(t,lesson,['transfer','near'],form)
        for group in (train,test):assert len({r['text'] for r in group})==len(group)
        for role in [0,1]:
            bags=[Counter(r['ids'][int(w[role]<0)] for r in train if r['role']==role) for w in WORLDS]
            assert all(b==bags[0] for b in bags)
            assert set(bags[0].values())=={2}
        # For each ordered menu, opposite assignments within the role.
        for fmt in ('learn','transfer','near'):
            for role in [0,1]:
                sub=[r for r in train+test if r['kind']==fmt and r['role']==role]
                cnt=Counter(tuple(r['ids'][::1-2*r['order']]) for r in sub)
                assert len(cnt)==6 and set(cnt.values())=={2}
                for menu in cnt:
                    peers=[r for r in sub if tuple(r['ids'][::1-2*r['order']])==menu]
                    assert peers[0]['ids']==peers[1]['ids'][::-1]

if __name__=='__main__':
    from learn import tokenizer
    from learning import DEVS
    for m in 'gq':
        t=tokenizer(m)
        for seed in DEVS:
            for held in [False,True]:
                check(t,twin_lesson(seed,held=held))
        print(m,'PASS same within-person inventories, same ordered menus, opposite choices')
