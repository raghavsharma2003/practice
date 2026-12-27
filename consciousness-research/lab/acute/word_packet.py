"""Prepare blinded two-by-two records independently from the saved text strings and token IDs."""
from pathlib import Path
from collections import defaultdict
import sys,json,random,gzip
from story_tables import load,clean,base,pulse,reverse,labels,shuffle,masked,codes,blocks,tokenizer

def sequences(root,m):
    for j in [0,1]:
        with gzip.open(root/f'{m}.{j}.rowdose.txt.gz','rt') as f:
            head=json.loads(next(f))
            rows=head['rows']
            n=0
            for line in f:
                r=json.loads(line)
                if 'story' in r and r['arm'] is None:
                    start=r['offset']
                    assert start==n
                    old=r['story']['ids']
                    u=json.loads(next(f))
                    assert u['offset']==start and u['arm']['control']=='lag_1'
                    new=u['story']['ids']
                    z=json.loads(next(f))['cross']
                    v,w=[x['story']['ids'] for x in z]
                    for values in zip(old,v,w,new,strict=True):
                        yield rows[n],values
                        n+=1
            assert n==len(rows)==768

def packet(m,dest):
    data=Path('outputs/transfer')
    review=Path('review/transfer')/m
    extra={}
    r,a,_,_,_=load(m,data,extra)
    keep,index=labels(a,review,m,'score',None)
    lines=masked({key:[s for s in extra[key] if s not in index] for key in ['first','cache']})
    index.update(codes(shuffle(lines,m),review/'cross'))
    fields=[a[clean],extra['first'],extra['cache'],a[pulse]]
    t=tokenizer(m,1)
    order=[1,2]
    random.Random(78191+ord(m)).shuffle(order)
    print(m,'intermediate columns',order,'1=token 2=cache')
    with gzip.open(dest/(m+'.jsonl.gz'),'wt') as f:
        for i,(row,ids) in enumerate(sequences(data,m)):
            assert row==r[i] and sorted(order)==[1,2]
            def arm(k):
                s=fields[k][i]
                x=ids[k]
                assert len(x)==40
                limit=next((n for n,j in enumerate(x) if j in t.all_special_ids),len(x))
                text=t.decode(x[:limit],clean_up_tokenization_spaces=False).split('\n')[0]
                assert row['opening']+text==s
                return dict(text=s,vote=index[s],first=t.decode(x[:1]),ids=x)
            arms=[arm(k) for k in [0,*order,3]]
            print(json.dumps(dict(topic=i//32,item=i//4,opening=row['opening'],role=i%2,
                                 eligible=bool(keep[i//2]),cells=arms),separators=(',',':')),file=f)
        assert i==1535

if __name__=='__main__':
    p=Path(sys.argv[1])
    p.mkdir(exist_ok=True,parents=True)
    for model in 'RH':packet(model,p)
    for model in 'RH':
        with gzip.open(p/(model+'.jsonl.gz'),'rt') as f,(p/(model+'.votes')).open('w') as out:
            for line in f:
                d=json.loads(line)
                d['cells']=[z['vote'] for z in d['cells']]
                print(json.dumps(d,separators=(',',':')),file=out)
