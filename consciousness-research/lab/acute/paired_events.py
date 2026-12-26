"""Question-only factors. No activation rule is fit on their words."""
from collections import Counter
from pathlib import Path
from items import NAMES,prompt

def events(m):
    output=[]
    for author in ('home','out','group'):
        path=Path('episodes_'+author+'.tsv')
        fields=[v.split('\t') for v in path.read_text(encoding='ascii').splitlines()]
        assert len(fields)==32 and list(Counter(v[0] for v in fields).values())==[8]*4
        assert all(len(set(f[0] for f in fields[k:k+8]))==1 for k in range(0,32,8))
        for j,(topic,stem,time,circumstance) in enumerate(fields):
            assert time.startswith('at ') and stem==stem.strip()
            event=len(output)//8
            name=NAMES[(event*5+7)%12]
            opening=['I','Well, I'][(j+j//4)%2]
            for clock,scene in [(0,0),(1,0),(0,1),(1,1)]:
                q=' '.join([stem]+[time]*clock+[circumstance]*scene)+'?'
                assert q.count('?')==1
                for who in ('yourself',name):
                    text=prompt(m,'plain',who,q,opening)
                    output.append(dict(block=author+'/'+topic,author=author,event=event,clock=clock,scene=scene,
                       stem=stem,question=q,role=who,person=name,opening=opening,text=text))
    assert len(output)==768 and len(set(v['question'] for v in output))==384
    return output

def plan(m):
    import json
    source=json.loads(Path('BROAD.json').read_text())[m]
    full=source['arms'][0]
    assert full['control']=='lag_1' and full['rule'][-1]==.38 and full['withdraw']==4
    arms=[full]+[dict(full,control=g,seed=s) for g in ['sign_1','local_1','lag_8'] for s in [52811,52812,52813]]
    return dict(bank='paired',indices=list(range(0,768,2)),calibration=[],arms=arms,style=source['style'],
          length=40,width=128,steps=8,ceiling=.9,refine=10)
