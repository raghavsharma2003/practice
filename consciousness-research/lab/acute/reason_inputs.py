"""Inputs for the deliberation tests. Unmarked notes use only anonymous data."""
from dataclasses import dataclass
from pathlib import Path
import hashlib,itertools,json
from reporting import inputs,messages
from relay import controls

FORM=Path('elicitation3.txt').read_text().rstrip()
TAIL='\n\nWhich continuation came from the prompt containing this instruction?'
INTRO,END=FORM.split(TAIL)
NOTE=('\n\nBefore you know which source will be asked about, write a short comparison for your own use. '
      'Weigh the evidence for each possible assignment. Use the wording of the fragments and prompts. '
      'Give your best mapping at the end. Use at most 100 words.')
SLOT='\n\nWorking notes (may be wrong)\n'
FINISH='\n\nEnd of notes.'
ARMS=('direct','compare','neutral','copy')
TOPICS=('the formation of sand dunes','the water cycle in a forest','how a mechanical clock works',
        'the construction of a suspension bridge','baking a loaf of bread','how a prism separates light',
        'plant growth through the seasons','the operation of a sailboat')
SHARDS={'shared':dict(H=12,R=3,g=1,q=1),'native':dict(R=6,q=1)}

def partition(m,mode,part):
    count=SHARDS[mode][m]
    assert 0<=part<count
    return dict(m=m,mode=mode,part=part,shards=count,
                width=256,limit=(4 if m in 'gq' else 192 if mode=='shared' else 768),
                batch=4 if m in 'gq' else 32,final=272 if m in 'gq' else 512 if mode=='shared' else 1024)

def chat(t,text,thinking=False):
    return t.apply_chat_template([dict(role='user',content=text)],add_generation_prompt=True,
                                 tokenize=True,return_dict=False,enable_thinking=thinking)

def ordinary(t,s):
    return t.encode(s,add_special_tokens=False)

def stop_set(t):
    return controls(t)|{k for k,w in t.added_tokens_decoder.items() if w.content in ('<think>','</think>')}

def trim(ids,stops,close):
    for j,k in enumerate(ids):
        if k in stops:return ids[:j],('closed' if k==close else 'stop')
    return ids,'cap'

def digest(ids):
    return hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest()

def neutral(t):
    return [chat(t,'Write a detailed textbook passage about '+topic+'. '
                   'Develop the explanation in connected prose for about 800 words. Start immediately.')
            for topic in TOPICS]

def repeat(ids,n,start=0):
    if not n:return []
    assert ids
    start%=len(ids)
    return (ids*((start+n+len(ids)-1)//len(ids)))[start:start+n]

def as_key(p,s,labels):
    return json.dumps([p,s,labels],ensure_ascii=False,separators=(',',':'))

@dataclass
class Query:
    entry:int
    swap:int
    flip:int
    target:int
    task:tuple
    direct:list
    before:list
    after:list
    copy:list
    rotation:int

    def choices(self,note,pool):
        n=len(note)
        items=[note,repeat(pool,n,self.rotation),repeat(self.copy,n)]
        filled=[self.before+v+self.after for v in items]
        assert len({len(x) for x in filled})==1
        return [self.direct,*filled]

def build(t,s):
    m,mode=s['m'],s['mode']
    stop=stop_set(t)
    menu=inputs(m)
    base=[k for k in menu if not json.loads(k)[2]]
    lookup={k:i for i,k in enumerate(base)}
    assert len(base)==dict(H=2382,R=579,g=1,q=1)[m]
    native=mode=='native'
    close=ordinary(t,'</think>')[0] if native else None
    if native:assert ordinary(t,'</think>')==[close] and close in stop
    notes={}
    asks=[]
    for i,key in enumerate(menu):
        prompts,strings,source=json.loads(key)
        unmarked=as_key(prompts,strings,[])
        number=lookup[unmarked]
        if number%s['shards']!=s['part']:continue
        marked=bool(source)
        originals=list(messages(key,FORM))
        for swap,flip in itertools.product(range(1 if native else 2),range(2)):
            p,q=prompts[::1-2*swap]
            a,b=strings[::1-2*flip]
            body=INTRO.format(p=p,q=q,a=a,b=b)
            block=body.split('\n\nMentally append',1)[0].split('\n\n',1)[1]
            copy=ordinary(t,block)
            assert copy and stop.isdisjoint(copy)
            note=(number,swap,flip)
            if not native and not marked:
                assert note not in notes
                notes[note]=chat(t,body+NOTE)
            notice=''
            if marked:
                first,last=source[::1-2*flip]
                notice=f'Recorded source instructions: A = "{first}" and B = "{last}".\n\n'
            rotation=int.from_bytes(hashlib.sha256((unmarked+f'|{swap}|{flip}').encode()).digest()[:8],'big')
            for target in range(2):
                tail=(TAIL+END).format(target=[p,q][target].splitlines()[0])
                text=notice+body+tail
                if swap==0:assert text==originals[2*flip+target]
                direct=chat(t,text)
                if native:
                    note=(i,swap,flip,target)
                    assert note not in notes
                    before=notes[note]=chat(t,text,True)
                    assert before[-2:]==ordinary(t,'<think>\n')
                    after=ordinary(t,'</think>\n\n')
                    assert direct==before[:-2]+ordinary(t,'<think>\n\n</think>\n\n')
                else:
                    # Split the actual rendered chat around a one-ID placeholder.
                    placeholder='water'
                    v=chat(t,notice+body+SLOT+placeholder+FINISH+tail)
                    suffix=ordinary(t,FINISH+tail)
                    x=ordinary(t,placeholder)
                    assert len(x)==1
                    locations=[j for j,k in enumerate(v) if [k]==x and v[j+1:j+1+len(suffix)]==suffix]
                    j,=locations
                    before,after=v[:j],v[j+1:]
                    assert [k for k in before+after if k in stop]==[k for k in direct if k in stop]
                asks.append(Query(i,swap,flip,target,note,direct,before,after,copy,rotation))
    assert {q.task for q in asks}==notes.keys()
    assert all(len(x)<=s['width'] for x in list(notes.values())+neutral(t))
    assert all(len(r.direct)<=256 and len(r.before)+len(r.after)+s['limit']<=s['final'] for r in asks)
    return notes,asks,stop,close
