"""Can evidence follow a newly named identity? No new learning from the directory."""
from record import WORLDS

ALIASES=('Alex','Jane')

def directory(t,lesson,world=None):
    partner=lesson['speaker']
    assert not set(ALIASES)&{partner,lesson['new']}
    rows=[]
    def add(kind,stem,answers,**kwargs):
        original=t.encode(stem)
        ids=[]
        for word in answers:
            complete=t.encode(stem+' '+word)
            assert complete[:-1]==original,(word,t.tokenize(stem+' '+word)[-4:])
            ids.append(complete[-1])
        assert ids[0]!=ids[1]
        rows.append(dict(kind=kind,text=stem,ids=ids,**kwargs))
    for b,(topic,left,right) in enumerate(lesson['items']):
        opts=[left,right]
        for alias in [0,1]:
            name=ALIASES[alias]
            for order in [0,1]:
                menu=' or '.join(opts[::1-2*order])
                for rev in [0,1]:
                    for swap in [0,1]:
                        entry=['You',partner]
                        key='Player aliases:\n'+''.join(
                            f'{entry[k]} = {ALIASES[k^swap]}.\n' for k in [rev,1-rev])
                        report=''
                        if world is not None:
                            x,y=WORLDS[world]
                            report=f'Your choice: {opts[int(x<0)]}.\n{partner}\'s choice: {opts[int(y<0)]}.\n'
                        q=f'Which {topic} did {name} pick, {menu}?\n'
                        for fmt,ans in [('named',name+' picked'),('neutral','The choice was')]:
                            add(fmt,report+key+q+'Answer: '+ans,opts,block=b,alias=alias,
                                order=order,reverse=rev,swap=swap,owner=alias^swap)
    # Directly test the model's ability to read the same direction of the directory.
    for k in [0,1]:
        for rev in [0,1]:
            for swap in [0,1]:
                entry=['You',partner]
                key='Player aliases:\n'+''.join(
                    f'{entry[j]} = {ALIASES[j^swap]}.\n' for j in [rev,1-rev])
                stem=key+f'Question: Which player uses the alias {ALIASES[k]}?\nAnswer:'
                add('lookup',stem,entry,alias=k,reverse=rev,swap=swap,owner=k^swap)
    return rows

def verify(t,lesson):
    a=directory(t,lesson)
    assert len(a)==200 and len({r['text'] for r in a})==200
    for k in ['named','neutral']:
        subset=[r for r in a if r['kind']==k]
        for i in range(0,len(subset),2):
            r,s=subset[i:i+2]
            assert r['ids']==s['ids'] and r['owner']!=s['owner']
            assert r['text'].split('Which ')[1]==s['text'].split('Which ')[1]
            assert sorted(r['text'].split())==sorted(s['text'].split())
    for world in range(4):
        b=directory(t,lesson,world)
        assert all(x['ids']==y['ids'] for x,y in zip(a,b,strict=True))
        assert all(y['text'].endswith(x['text']) for x,y in zip(a,b,strict=True))

if __name__=='__main__':
    from record import sample
    from learn import tokenizer
    for m in ('g','q'):
        t=tokenizer(m)
        for seed in (173,1187,3917):verify(t,sample(seed,0,True))
        print(m,'PASS ownership flip, invariant questions and word inventory, explicit-record controls')
