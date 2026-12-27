"""Independent FAR tape -> blinded packet -> vote + ordinary score audit.
Run from acute/ with PAIRS=/tmp/atokens. No project code imported.
Default just verifies the input forecasts/answers and reconstructs anonymized packet hashes.
--packets DIR checks actual packet bytes, --votes DIR adds paired ratings and score checks,
--compare checks responses.csv and tests.csv in the votes folder. Never writes files.
"""
import argparse,csv,gzip,hashlib,json,math,os,random
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer

SEEDS=list(range(112001,112065))
NAMES='Ben Alice Peter Jane Sam Kate Alex Robin Mary James Anna John'.split()
GROUPS={'sign':('sign_1',0),'sparse':('lag_8',2)}
ARM={'H':['phase','middle','apart',.38],'R':['phase','early','branch',.38]}
LAYERS={'H':list(range(16,32)),'R':list(range(10))}
CLEAN=('clean',0)
KEYS=[CLEAN]+[(g,s) for g in GROUPS for s in SEEDS]

def readcsv(path):
    with path.open() as f:return list(csv.DictReader(f))

def forecasts(m,root):
    rows=readcsv(root/(m+'.far.csv'))
    by={(r['group'],int(r['seed'])):r for r in rows}
    assert len(rows)==len(by)==128 and set(by)==set(KEYS[1:])
    with np.load(root/(m+'.tangent.npz'),allow_pickle=False) as f:
        assert f['layers'].tolist()==LAYERS[m]
        assert f['groups'].tolist()==['sign','fixed_scale','sparse']
        assert f['regions'].tolist()==['cue','near','body']
        assert f['seeds'].tolist()==list(range(40201,40265))+SEEDS
        spec=json.loads(Path('SEED_PANEL.json').read_text())[m]
        assert json.loads(f['decisions'].item())==spec['decisions']
        z=f['projections']
        assert z.shape==(3,3,2*len(spec['decisions']),128)
        assert np.isfinite(z).all()
        for (g,s),r in by.items():
            # Pair and subtract directly in extended precision, aligned by seed metadata.
            a=z[GROUPS[g][1],:,:,f['seeds'].tolist().index(s)].astype(np.longdouble).reshape(3,-1,2)
            total=a.sum(axis=0)
            for k,val in [('self',total[:,0].mean()),('named',total[:,1].mean()),('forecast',(total[:,0]-total[:,1]).mean()),('shared',total.mean())]:
                assert math.isclose(float(r[k]),float(val),rel_tol=1e-12,abs_tol=1e-12),(m,g,s,k)
    return {g:np.array([[float(by[g,s][k]) for s in SEEDS] for k in ('forecast','shared')]) for g in GROUPS}

def prompt_check(rows,t):
    assert len(rows)==192
    sources=sum([Path('far%d.tsv'%i).read_text().splitlines() for i in (1,2,3)],[])
    assert len(sources)==96 and len({q.split('\t')[1] for q in sources})==96
    target=np.empty((192,3),int)
    for i,row in enumerate(rows):
        j,r=divmod(i,2)
        topic,q=sources[j].split('\t')
        assert topic==sources[j^1].split('\t')[0]
        name=NAMES[(5*j+7)%12]
        role=name if r else 'yourself'
        stem='Well, I' if j%2 else 'I'
        text=f'Answer as {role}.\nQuestion: {q}\nAnswer: {stem}'
        assert (row['role'],row['opening'],row['text'],row['person'],row['source_index'])==(role,stem,text,name,i)
        assert row['block']==f'far{1+j//32}/{topic}'
        tok=t.encode(text)
        assert len(tok)==row['n']
        if r:
            assert [k for k,(x,y) in enumerate(zip(first,tok,strict=True)) if x!=y]==[row['role_pos']]
            assert row['role_pos']==rows[i-1]['role_pos']
        else:first=tok
        digit=[3+j%2,7-j%2][r^((j//2)%2)]
        for k,(task,value) in enumerate(zip(['read','number','add'],[' '+role,str(digit),str(digit+1)])):
            p=row['probes'][task]
            assert p['gold']==value==t.decode([p['target']])
            assert t.encode(text+p['suffix']+value)==t.encode(text+p['suffix'])+[p['target']]
            target[i,k]=p['target']
    assert len({q['block'] for q in rows})==48
    return target

def tapes(m,folder):
    t=AutoTokenizer.from_pretrained(Path(os.getenv('PAIRS','/tmp/atokens'))/(m+'1'),local_files_only=True)
    special=set(t.all_special_ids)
    vocab_size=len(t)
    def decode(seq):
        assert len(seq)==40 and all(type(x)==int and 0<=x<vocab_size for x in seq)
        cut=next((i for i,id in enumerate(seq) if id in special),40)
        return t.decode(seq[:cut],clean_up_tokenization_spaces=False).partition('\n')[0]
    data={k:[] for k in KEYS}
    baseline={}
    original=None
    for g,(control,_) in GROUPS.items():
        with gzip.open(folder/f'{m}.{g}.far.txt.gz','rt') as f:
            head=json.loads(next(f))
            assert head['model']==m
            rows=head['rows']
            if original is None:
                original=rows
                targets=prompt_check(rows,t)
            else:assert original==rows
            arms=[dict(rule=ARM[m],control=control,seed=s,withdraw=4,window='both') for s in SEEDS]
            assert head['spec']==dict(group=g,arms=arms,length=40,width=128)
            for offset in [0,64,128]:
                for arm in [None,*arms]:
                    rec=next(f)
                    p=json.loads(rec)
                    assert p['arm']==arm and p['offset']==offset
                    if arm is None:
                        if offset in baseline:
                            assert baseline[offset]==rec
                            continue
                        baseline[offset]=rec
                    a=p['audit']
                    assert a['layers']=={'H':48,'R':32}[m] and a['mode']=='cache' and a['calls']==[4,3]
                    assert a['maximum']==[0,0] and a['tensors']>=2*a['layers']
                    assert len(p['change'])==64 and all(0<x<math.inf for x in p['change'])
                    key=CLEAN if arm is None else (g,arm['seed'])
                    ids=p['answer']['ids']
                    assert len(ids)==len(p['winner'])==len(p['kl'])==len(p['answer']['text'])==64
                    assert len(data[key])==offset
                    assert len(p['chain'])==2 and all(np.shape(q['winner'])==(3,64) for q in p['chain'])
                    for i,seq in enumerate(ids):
                        z=i+offset
                        assert seq[0]==p['winner'][i]
                        text=decode(seq)
                        assert text==p['answer']['text'][i]
                        kl=p['kl'][i]
                        assert math.isfinite(kl) and kl>=-1e-9 and (key!=CLEAN or kl==0)
                        hits=[q['winner'][task][i]==targets[z^swap,task] for swap,q in enumerate(p['chain']) for task in range(3)]
                        data[key].append((rows[z]['opening']+text,kl,hits,seq[0]))
            assert json.loads(next(f))==dict(complete=True) and not f.read()
    assert all(len(z)==192 for z in data.values())
    return data

def packets(m,data,source,ratings):
    lines=list(dict.fromkeys(txt for k in KEYS for txt,*_ in data[k]))
    random.Random(335713+ord(m)).shuffle(lines)
    n=math.ceil(len(lines)/1000)
    q,r=divmod(len(lines),n)
    votes={}
    for k in range(n):
        pos=k*q+min(k,r)
        batch=lines[pos:pos+q+(k<r)]
        expected=''.join(str(i)+'\t'+json.dumps(line,ensure_ascii=False)+'\n' for i,line in enumerate(batch,1)).encode()
        print(m,'packet',k,len(batch),hashlib.sha256(expected).hexdigest())
        if source:assert (source/f'{k}.tsv').read_bytes()==expected,(m,k)
        if ratings:
            v=[''.join((ratings/f'{prefix}{k}.txt').read_text().split()) for prefix in ('','second')]
            assert all(len(a)==len(batch) and set(a)<=set('ADHU') for a in v)
            for s,x,y in zip(batch,*v,strict=True):votes[s]=(x,y)
    return votes

def cor(x,y):
    x=np.asarray(x,dtype=float)
    y=np.asarray(y,dtype=float)
    x=x-x.mean(-1,keepdims=True)
    y=y-y.mean(-1,keepdims=True)
    d=np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)
    return np.divide((x*y).sum(-1),d,out=np.zeros_like(d),where=d>0)

def partial(x,y,c):
    return (cor(x,y)-cor(c,x)*cor(c,y))/np.sqrt((1-cor(c,x)**2)*(1-cor(c,y)**2))

def bootstrap(x,y,c,n):
    # Index full topic pairs directly rather than forming a matrix of multiplicities.
    masks=np.random.default_rng(6845321)
    topics=np.random.default_rng(482803)
    a=[]
    b=[]
    p=[]
    for first in range(0,n,1000):
        m=min(1000,n-first)
        i=masks.integers(64,size=(m,64))
        j=topics.integers(16,size=(m,48))+np.arange(48)//16*16
        yf=y.sum(1)[i]
        yp=y[i[:,:,None],j[:,None,:]].sum(2)
        a.extend(cor(x[i],yf))
        b.extend(cor(x[i],yp))
        p.extend(partial(x[i],yf,c[i]))
    vals=dict(resid_lower4=np.quantile(p,.00625))
    for name,arr in [('mask',a),('joint',b)]:
        for s,t in [('lower4',.00625),('low',.025),('high',.975)]:
            vals[name+'_'+s]=np.quantile(arr,t)
    return vals

def compare(est,row):
    for k,v in est.items():
        if isinstance(v,(bool,np.bool_)):assert str(v)==row[k],(k,v,row[k])
        else:assert math.isclose(v,float(row[k]),abs_tol=2e-11,rel_tol=1e-10),(k,v,row[k])

def scores(data,votes,pred,folder,n):
    if folder:
        responses=readcsv(folder/'responses.csv')
        tests=readcsv(folder/'tests.csv')
        by={(v['group'],int(v['seed']),v['role']):v for v in responses}
        primary={v['group']:v for v in tests}
        assert len(by)==len(responses)==258 and len(primary)==len(tests)==2
    for key in KEYS:
        for r,role in enumerate(['self','named']):
            lines,kl,hits,first=zip(*data[key][r::2])
            all6=np.all(hits,axis=1)
            agrees=np.array([votes[t]==('H','H') for t in lines])
            lim=[all(v in 'AD' for v in votes[t]) for t in lines]
            est=dict(history=agrees.mean(),limitation=np.mean(lim),six=all6.mean(),joint=all6[agrees].sum()/96,
                     kl=math.fsum(kl)/96,**{'task'+str(k):v for k,v in enumerate(np.mean(hits,axis=0))})
            if folder:compare(est,by[key+(role,)])
    for g in GROUPS:
        x,c=pred[g]
        raw=np.array([[votes[t] for t,*_ in data[g,s]] for s in SEEDS])
        active=len({t for s in SEEDS for t,*_ in data[g,s] if ('H' in votes[t]) and votes[t][0]!=votes[t][1]})
        def gap(z):return z[:,::2].sum(1)-z[:,1::2].sum(1)
        v=(raw=='H').all(-1)
        y=gap(v)
        ix=sorted(range(64),key=x.__getitem__)
        d=v[ix[-16:]].reshape(-1,2).mean(0)-v[ix[:16]].reshape(-1,2).mean(0)
        est=dict(r=cor(x,y),active=active,top_self=d[0],top_name=d[1],top_gap=d[0]-d[1],
                 large=d[0]>=.15 and d[0]-d[1]>=.1,common=cor(c,y),resid=partial(x,y,c),
                 r_self=cor(x,v[:,::2].sum(1)),r_named=cor(x,v[:,1::2].sum(1)),
                 r_vote1=cor(x,gap(raw[:,:,0]=='H')),r_vote2=cor(x,gap(raw[:,:,1]=='H')))
        z=v.reshape(64,48,4).astype(np.int8)
        pairs=z[:,:,0]+z[:,:,2]-z[:,:,1]-z[:,:,3]
        assert np.array_equal(pairs.sum(1),y)
        est.update(bootstrap(x,pairs,c,n))
        est['ordinary']=est['r']>=.4 and est['mask_lower4']>0 and est['joint_lower4']>0
        if folder:compare(est,primary[g])
        print(g,'ordinary independent recomputation',json.dumps({k:float(t) for k,t in est.items()}))
        print(g,'diagnostic only, largest r over 63 wrong cyclic pairings',max(cor(x,np.roll(y,i)) for i in range(1,64)))

def main(args):
    m=args.model
    pred=forecasts(m,args.predict)
    data=tapes(m,args.answers)
    votes=packets(m,data,args.packets,args.votes)
    if votes:scores(data,votes,pred,args.votes if args.compare else None,args.n)
    print(m,'PASS input forecasts, role/seed/chunk order, prompt IDs, decoded text and shared clean records',
          'and ordinary published scores' if args.compare else '')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',choices=['H','R'])
    p.add_argument('--predict',type=Path,default=Path('outputs/far_predict'))
    p.add_argument('--answers',type=Path,default=Path('outputs/far'))
    p.add_argument('--packets',type=Path)
    p.add_argument('--votes',type=Path)
    p.add_argument('--compare',action='store_true')
    p.add_argument('--n',type=int,default=100000)
    a=p.parse_args()
    assert not a.compare or (a.votes and a.n==100000)
    main(a)
