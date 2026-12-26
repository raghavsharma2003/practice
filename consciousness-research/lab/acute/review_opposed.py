"""Prepare masked referee materials directly from the original BROAD archive and blind ratings."""
import random,hashlib,gzip,json,sys,csv
from pathlib import Path

def worker(m,z,path):
    rng=random.Random(9140873+ord(m))
    with gzip.open(Path('outputs/broad')/(m+'.broad.txt.gz'),'rt') as f:
        read=lambda:json.loads(next(f))
        head=read()
        bank=head['rows']
        arms=head['spec']['arms']
        blocks=range(0,len(bank),64)
        base=[read()['base'] for _ in blocks]
        extra=read()
        obs=[(ix,[read() for _ in range(1+len(arms))]) for ix in blocks]
        assert read()==dict(complete=True) and not f.read()
    ids=list('ABCDEFGHIJKLMN')
    rng.shuffle(ids)
    key={k:(v['control'],v['seed']) for k,v in zip(ids,arms,strict=True)}
    # The direction of the designated comparison is withheld. Family labels are opaque.
    pair=sorted(k for k,v in key.items() if v[0] in ['lag_1','reverse_1'])
    families=['local_1','sign_1','lag_8','circle_1']
    rng.shuffle(families)
    groups=[sorted(k for k,v in key.items() if v[0]==g) for g in families]
    with (path/'comparisons.txt').open('a') as f:print(z,'test',*pair,'triplets',*map(''.join,groups),file=f)
    codes=['O']+ids
    texts={}
    def collect(k,i,v):
        t=[r['opening']+s for r,s in zip(bank[i:i+64],v['text'],strict=True)]
        texts.setdefault(k,[]).extend(t)
    for i,b in zip(blocks,base,strict=True):collect('base',i,b)
    for i,batch in obs:
        for j,q in enumerate(batch):
            assert q['offset']==i and q['arm']==([None]+arms)[j]
            for scale in (['raw','matched'] if j else ['raw']):
                collect((codes[j],scale),i,q[scale])
    distinct=list(dict.fromkeys(s for values in texts.values() for s in values))
    random.Random(335713+ord(m)).shuffle(distinct)
    root=Path('review/broad')/m
    names=range((len(distinct)+999)//1000)
    def code(p):
        return ''.join(''.join((root/(p+str(j)+'.txt')).read_text().split()) for j in names)
    labels=dict(zip(distinct,code(''),strict=True))
    other=dict(zip(distinct,code('second'),strict=True))
    # Replace token IDs by a random bijection shared across trials to hide token identity.
    vocab={}
    def alias(t):
        if t not in vocab:vocab[t]=len(vocab)
        return vocab[t]
    rows=[]
    context=[]
    for i,batch in obs:
        for j,q in enumerate(batch):
            for k in (['raw','matched'] if j else ['raw']):
                stats=q[k]['stats']
                for p in range(64):
                    r=bank[i+p]
                    s=texts[codes[j],k][i+p]
                    task=['read','number','add']
                    target=[alias(bank[i+(p^h)]['probes'][u]['target']) for h in range(2) for u in task]
                    choices=[alias(part['winner'][idx][p]) for part in q['chain'] for idx in range(3)]
                    if codes[j] in pair+['O']:
                        context.append(dict(item=(i+p)//2,side='self' if p%2==0 else 'name',
                            arm=codes[j],scale=k,a=labels[s],b=other[s],winner=alias(stats['winner'][p]),
                            question=r['question'],answer=s,opening=r['opening']))
                    rows.append(dict(model=z,item=(i+p)//2,topic=(i+p)//16,author=(i+p)//192,
                        side='self' if p%2==0 else 'name',opening=r['opening'],arm=codes[j],scale=k,
                        a=labels[s],b=other[s],winner=alias(stats['winner'][p]),kl=stats['kl'][p],
                        gain=stats['gain'][p],h2=stats['h2'][p],alpha=q[k]['alpha'][p] if k=='matched' else 1.,
                        goal=' '.join(map(str,target)),chosen=' '.join(map(str,choices)),
                        length=len(s),words=len(s.split()),line=hashlib.sha256(s.encode()).hexdigest()[:12]))
    rng.shuffle(rows)
    with (path/(z+'.csv')).open('w') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    rng.shuffle(context)
    with (path/(z+'.answers.csv')).open('w') as f:
        w=csv.DictWriter(f,list(context[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(context)
    print(z,m,'key',key)
    # Optional damage packet, only the independent competency checks clean vs full.
    vv=[]
    for code,q in zip(['O',next(k for k,v in key.items() if v[0]=='lag_1')],extra['results'],strict=True):
        for i,result in enumerate(q['tasks']):
            for n,(x,y) in enumerate(zip(result['win'],result['answer'],strict=True)):
                vv.append([code,'ordinary',i,n,alias(y),alias(x)])
        for v in q['reuse']:
            for i,d in enumerate(v['results']):
                for n,(x,y) in enumerate(zip(d['winner'],d['answer'],strict=True)):
                    vv.append([code,'carrier_'+str(v['speaker']),i,n,alias(y),alias(x)])
    with (path/(z+'.ability.csv')).open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['arm','panel','assignment','row','goal','chosen'])
        w.writerows(vv)
    for p in [path/(z+'.csv'),path/(z+'.ability.csv')]:print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())

if __name__=='__main__':
    path=Path(sys.argv[1])
    path.mkdir(exist_ok=False)
    for m,z in zip('RH','PQ'):worker(m,z,path)
