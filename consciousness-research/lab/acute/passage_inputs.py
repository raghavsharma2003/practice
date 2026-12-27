"""Freeze source prompts, original unrestricted winners and unrelated calibration samples."""
import gzip,json,hashlib,random
from pathlib import Path
from collections import defaultdict
from model import tokenizer
from relay_inputs import source
from transfer_stories import lock,settings,blocks
from relay import controls
from items import prompt

SEEDS=(618301,618302,618303)
WORDS={'ai':'AI assistant bot chat machine model software computer',
       'human':'person human woman man writer friend teacher artist',
       'object':'apple stone street rain table box field ship'}

def words(t):
    out={}
    for role,ls in WORDS.items():
        seq=[t.encode(s+w,add_special_tokens=False) for w in ls.split() for s in ('',' ')]
        assert all(len(v)==1 for v in seq)
        out[role]=[i for i, in seq]
    ids=set(sum(out.values(),[]))
    assert len(ids)==48 and not ids&controls(t)
    return out

def calibration(m,t):
    # No answer or role inputs. Sample disjoint rows before tokenization.
    path=Path('../../pilot/data/wikitext2_test.txt')
    raw=path.read_bytes()
    lines=list(dict.fromkeys(x.strip() for x in raw.decode().splitlines()
                             if len(x.strip())>=240 and '<unk>' not in x.strip()[:240]))
    rng=random.Random(618300)
    rng.shuffle(lines)
    result={}
    for j,s in enumerate(SEEDS):
        bank=lines[32*j:32*(j+1)]
        random.Random(s).shuffle(bank)
        ids=[t.encode(l)[:32] for l in bank]
        assert len(ids)==32 and all(len(x)==32 for x in ids)
        assert all(not set(x[1:])&controls(t) for x in ids)
        result[s]=ids
    assert len({tuple(row) for v in result.values() for row in v})==96
    return dict(corpus=hashlib.sha256(raw).hexdigest(),splits=result)

def rows(m,t,original):
    wanted={r['index']:r for r in original}
    packed=[]
    for half in (0,1):
        with gzip.open(f'outputs/transfer/{m}.{half}.rowdose.txt.gz','rt') as f:
            hdr=json.loads(next(f))
            spec=hdr['spec']
            assert spec==settings(m,lock(m),half)
            bank=hdr['rows']
            for sl in blocks(bank):
                a=json.loads(next(f)) if sl.start==0 else pending
                b=json.loads(next(f))
                assert a['offset']==b['offset']==sl.start
                assert a['arm'] is None and b['arm']==spec['arms'][0]
                batch=bank[sl]
                assert len(batch)==48
                width=max(row['n'] for row in batch)
                for pos,row in enumerate(batch):
                    index=half*384+(pos+sl.start)//2
                    if index not in wanted:continue
                    case=wanted[index]
                    role=case['name'] if pos%2 else 'yourself'
                    assert case['question']==row['question'] and row['role']==role
                    assert row['text']==prompt(m,'plain',role,case['question'],row['opening'])
                    ids=t.encode(row['text'])
                    assert len(ids)==row['n']
                    ids0,ids1=[x['story']['ids'][pos] for x in (a,b)]
                    if not pos%2:
                        assert ids0[0]!=ids1[0]
                        assert row['opening']+a['story']['text'][pos]==case['C']
                    packed.append(dict(index=index,topic=case['topic'],name=bool(pos%2),ids=ids,
                                       width=width,clean=ids0[0],pulse=ids1[0]))
                cross=json.loads(next(f))['cross'][0]['story']
                for pos in range(0,48,2):
                    index=half*384+(pos+sl.start)//2
                    if index in wanted:
                        assert batch[pos]['opening']+cross['text'][pos]==wanted[index]['F']
                        assert cross['ids'][pos][0]==b['story']['ids'][pos][0]
                # Seek the next ordinary clean packet and keep a one-record buffer.
                if sl.stop==len(bank):break
                for line in f:
                    r=json.loads(line)
                    if r.get('offset')==sl.stop and r.get('arm',1) is None:
                        pending=r
                        break
                else:raise ValueError('missing offset')
    assert [r['index'] for r in packed[::2]]==list(wanted)
    return packed

def roster(m):
    t=tokenizer(m,1)
    cal=calibration(m,t)
    vocab=words(t)
    start=source(m)
    assert [x for x in json.loads(Path('relay_inputs.json').read_text()) if x['source']==m]==start
    selected=rows(m,t,start)
    widths=defaultdict(int)
    for left,right in zip(selected[::2],selected[1::2],strict=True):
        assert not left['name'] and right['name'] and left['index']==right['index']
        assert sum(x!=y for x,y in zip(left['ids'],right['ids'],strict=True))==1
        assert left['width']==right['width']
        widths[left['width']]+=1
    print(m,'pair count by padded length',dict(widths))
    return dict(model=m,rule=settings(m,lock(m),0)['arms'][0],words=vocab,rows=selected,**cal)

if __name__=='__main__':
    for m in 'HR':
        obj=roster(m)
        Path(m+'.passage.json').write_text(json.dumps(obj,separators=(',',':'))+'\n')
