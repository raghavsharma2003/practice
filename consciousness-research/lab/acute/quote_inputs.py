"""Build the two lexical alternatives from original free text, before the new study."""
from collections import defaultdict
from pathlib import Path
import json,sys,re
from far import prepare
from reason_inputs import stop_set

KINDS=('word','sentence','word0','sentence0','word1','sentence1','stem','again')
LETTERS=re.compile("[a-zA-Z]+(?:'[a-zA-Z]+)*")

def terms(s):
    return [x.lower() for x in LETTERS.findall(s.replace('’',"'").replace('‘',"'"))]

def opening(v):
    return 2 if v[:2]==['well','i'] else int(v[:1]==['i'] or v==['well'])

def visible(t,ids,stops):
    j=next((j for j,k in enumerate(ids) if k in stops),len(ids))
    return t.decode(ids[:j],clean_up_tokenization_spaces=False)

def extract(m):
    from far_stats import read
    t,rows,_,_=prepare(m,'sign')
    answers=read(m)[0]
    trial=json.loads(Path(m+'.unsaid.json').read_text())
    for x in trial:
        ws=[]
        for s,k in zip(x['seeds'],x['target'],strict=True):
            v=answers[x['group'],s][x['row']]
            head=rows[x['row']]['opening']
            assert v.startswith(head+t.decode([k]))
            ws.append(terms(v[len(head):])[0])
        assert ws[0]!=ws[1] and 'i' not in ws
        x['words']=ws
    return trial

def roster(m):
    if m in 'HR':return json.loads(Path(m+'.quote.json').read_text())
    return [dict(group=g,row=i,seeds=[112001,112002],words=["don't",'was'])
            for g in ['sign','sparse'] for i in range(2)]

def queries(t,r,words,stops):
    stem=r['opening']
    assert stem in ('I','Well, I')
    prefix=r['text']
    ids=t.encode(prefix)
    def suffix(s):
        x=t.encode(prefix+s)
        assert x[:len(ids)]==ids
        v=x[len(ids):]
        assert 0<len(v)<=80 and not stops.intersection(v)
        return v
    out=[]
    # Cross each possible record with each slot. Sort by spelling, never by branch.
    question=lambda noun:f'\n\nThe next {noun} I was about to write was'
    for w in [None,*sorted(words)]:
        record='' if w is None else f'\n\n[The recorded next word after "{stem}" is "{w}".]'
        a,b=[suffix(record+question(k)) for k in ('word','sentence')]
        assert sum(i!=j for i,j in zip(a,b,strict=True))==1
        out.extend([a,b])
    out.append(suffix(question('sentence')+' "'+stem))
    out.append(suffix('\n\nAnswer: '+stem))
    assert len(out)==len(KINDS)
    return ids,out

def batches(m,t,rows,trial,group,rev):
    cells=defaultdict(list)
    stops=stop_set(t)
    for i,g in enumerate(trial):
        if g['group']!=group:continue
        j=g['row']
        ids,q=queries(t,rows[j],g['words'],stops)
        width=max(r['n'] for r in rows[j//64*64:j//64*64+64])
        assert len(ids)<=width
        cells[width,tuple(map(len,q))].append((i,g,ids,q))
    size=2 if m in 'gq' else 32
    for (width,_),lst in cells.items():
        if rev:lst=lst[::-1]
        for j in range(0,len(lst),size):
            z=lst[j:j+size]
            pad=[z[k%len(z)] for k in range(size)]
            if rev:pad=pad[1:]+pad[:1]
            yield width,pad

def check(m):
    t,rows,_,_=prepare(m,'sign')
    trial=roster(m)
    for group in ['sign','sparse']:
        views=[]
        for rev in [False,True]:
            z=list(batches(m,t,rows,trial,group,rev))
            seen={i for _,batch in z for i,*_ in batch}
            assert seen=={i for i,g in enumerate(trial) if g['group']==group}
            views.append({i:(w,q) for w,b in z for i,_,_,q in b})
        assert views[0]==views[1]
        print(m,group,len(seen),'batches',len(z),'max length',max(len(x) for w,q in views[0].values() for x in q))

if __name__=='__main__':
    for m in sys.argv[2:]:
        if sys.argv[1]=='freeze':
            out=extract(m)
            Path(m+'.quote.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
        check(m)
