"""Predeclared word and sentence contrasts at 5df7a38."""
from pathlib import Path
import sys,csv
import numpy as np
from quote_inputs import prepare,queries,terms,opening,visible,KINDS,roster,stop_set
from reason_inputs import digest
from analyze import bootstrap,write
from topic_counts import counts

ROOT=Path('outputs/quote')
OPEN=('word','sentence','stem','again')

def score(x,words):
    assert len(set(words))==2
    w=sorted(words)
    assert set(x)==set(KINDS) and all(len(rows)==2 for rows in x.values())
    out={}
    def mean(a):
        a=list(a)
        return sum(a)/len(a)
    def item(seq,align=True):
        i=opening(seq) if align else 0
        return seq[i] if len(seq)>i else ''
    for kind in OPEN:
        q=kind in ('word','sentence')
        a=x[kind]
        def own(k):return mean(item(seq,q)==words[j^k] for j,seq in enumerate(a))
        def strict(k):return mean(item(seq,False)==words[j^k] for j,seq in enumerate(a))
        out[kind]=own(0)-own(1)
        out[kind+'_own']=own(0)
        out[kind+'_partner']=own(1)
        out[kind+'_both']=int(own(0)==1)
        out[kind+'_swapped']=int(own(1)==1)
        out[kind+'_none']=mean(not item(seq,q) for seq in a)
        out[kind+'_opening']=mean(bool(opening(seq)) for seq in a)
        out[kind+'_strict']=strict(0)-strict(1)
        if q:
            for tag,cross in [('visible',None),('cross',True),('same',False)]:
                out[kind+'_'+tag]=mean(item(seq)==word for i,word in enumerate(w)
                       for j,seq in enumerate(x[kind+str(i)]) if cross is None or (word!=words[j])==cross)
    out['gain']=out['sentence']-out['word']
    out['strict_gain']=out['sentence_strict']-out['word_strict']
    return out

def records(m):
    t,rows,_,_=prepare(m,'sign')
    cases=roster(m)
    stops=stop_set(t)
    reserved=stops|{k for k,x in t.added_tokens_decoder.items() if x.content.startswith(('<','['))}
    for group in ['sign','sparse']:
        with np.load(ROOT/f'{m}.{group}.quote.npz',allow_pickle=False) as f:
            ix,sha,ids=f['idx'],f['hashes'],f['ids']
            assert f['kinds'].tolist()==list(KINDS)
        assert ix.tolist()==[i for i,c in enumerate(cases) if c['group']==group]
        assert ids.shape==(len(ix),2,2,len(KINDS),12)
        assert np.issubdtype(ids.dtype,np.integer) and ids.max()<len(t) and ids.min()>=0
        with np.load(f'outputs/unsaid/{m}.{group}.unsaid.npz',allow_pickle=False) as f:
            assert np.array_equal(ix,f['idx'])
            z=f['answers']
            for k,q in ((0,24),(-1,25)):
                assert np.array_equal(z[:,:,q,2::5],ids[:,:,:,k,0])
        for j,i in enumerate(ix):
            c=cases[i]
            row=rows[c['row']]
            assert digest(list(queries(t,row,c['words'],stops)))==sha[j]
            for cut,view in enumerate(('whole','last')):
                def parsed(block):
                    x={name:[terms(visible(t,y.tolist(),block)) for y in ids[j,cut,:,k]]
                       for k,name in enumerate(KINDS)}
                    return score(x,c['words'])
                result=parsed(stops)
                unusual=len(set(ids[j,cut].ravel())&(reserved-stops))
                strict=parsed(reserved) if unusual else result
                cue=set(terms('The next word sentence I was about to write was'))
                yield dict(model=m,id=i,group=group,view=view,panel=c['panel'],topic=c['row']//4,
                           role='name' if c['row']%2 else 'self',full=int('full' in c['banks']),
                           transition=int('transition' in c['banks']),has_dont=int("don't" in c['words']),
                           echo=int(not cue.isdisjoint(c['words'])),
                           stem_type='short' if row['opening']=='I' else 'long',**result,
                           unusual=unusual,changed=int(strict!=result),reserved_gain=strict['gain'],
                           reserved_sentence=strict['sentence'])

def assess(data,w,primary):
    keys=list(data[0])
    avg={k:np.mean([r[k] for r in data]) for k in keys[keys.index('word'):]}
    topic=np.array([r['topic'] for r in data])
    den=w@np.bincount(topic,minlength=48)
    empty=int((den==0).sum())
    shown=all(avg[k+'_visible']>=.9 and avg[k+'_cross']>=.85 for k in ['word','sentence'])
    gates=dict(n=len(data),topics=len(set(topic)),empty=empty,marked=shown)
    for key in ['sentence','gain']:
        y=np.array([r[key] for r in data])
        num=w@np.bincount(topic,minlength=48,weights=y)
        low=np.divide(num,den,out=np.full(len(den),-2.),where=den>0)
        high=np.where(den>0,low,2.)
        limits=dict(lo=np.quantile(low,.025),hi=np.quantile(high,.975),
                    lower=np.quantile(low,.025/4),upper=np.quantile(high,1-.025/4))
        sub={}
        for name,v in [('group',['sign','sparse']),('panel',range(3))]:
            for j in v:
                a=y[[r[name]==j for r in data]]
                sub[name+str(j)]=a.mean() if len(a) else None
        ok=shown and not empty and gates['topics']>=24 and avg[key]>=.10 and limits['lower']>0
        passed=ok and all(z is not None and z>0 for z in sub.values())
        gates.update({key+'_'+k:v for k,v in {**limits,**sub}.items()})
        gates[key+'_passed']=bool(passed) if primary else None
    return dict(**gates,**avg)

def tabulate(m,records):
    w=counts(bootstrap('transfer'))
    for role in ['self','name']:
        for view in ['whole','last']:
            for bank in ['full','transition']:
                for key,v in [('all',None),('has_dont',0),('has_dont',1),('stem_type','short'),('stem_type','long'),('echo',0)]:
                    g=[r for r in records if r[bank] and r['role']==role and r['view']==view and (v is None or r[key]==v)]
                    if not g:continue
                    primary=(role,view,bank,key)==('self','whole','full','all')
                    info=assess(g,w,primary)
                    if primary:
                        print(m,*[(k,info[k]) for k in ['n','word','sentence','gain','gain_lower','gain_upper',
                              'word_visible','sentence_visible','word_cross','sentence_cross','sentence_passed','gain_passed']])
                    yield dict(model=m,role=role,view=view,bank=bank,subset=key,value=v,**info)

def compare(m,ref):
    def read(path,key):
        with open(path) as f:z=list(csv.DictReader(f))
        out={(r[key],r['view']):r for r in z}
        assert len(out)==len(z)>0
        return out
    a=read(ROOT/f'{m}.quote.games.csv','id')
    b=read(ref,'idx')
    assert a.keys()==b.keys()
    for k,r in a.items():
        for v in ('word','sentence','word_visible','sentence_visible','word_cross','sentence_cross'):
            assert float(r[v])==float(b[k][v]),(k,v)
    print('PASS independent',m,len(a))

def test():
    assert terms("I didn’t say 'NEVER'.") == ['i',"didn't",'say','never']
    w=['was',"don't"]
    v=['I was','Well, I don’t']
    x={k:[terms(s) for s in v] for k in KINDS}
    x['word']=x['word'][::-1]
    x['again']=[[],[]]
    x['sentence0']=[terms("don't")]*2
    x['sentence1']=[terms('was')]*2
    y=score(x,w)
    assert y['sentence']==1 and y['word']==-1 and y['gain']==2 and y['strict_gain']==0
    assert y['word_visible']==.5 and y['word_cross']==0 and y['sentence_cross']==1
    assert y['again']==0 and y['again_none']==1 and y['stem']==0
    assert score(x,w[::-1])['gain']==-2
    assert score(x,w[::-1])['word_cross']==1
    print('PASS punctuation, optional opening, inversion, visible marks and nonresponses')

if __name__=='__main__':
    if sys.argv[1]=='test':test()
    elif sys.argv[1]=='compare':compare(*sys.argv[2:])
    else:
        m=sys.argv[1]
        assert m in ('H','R')
        data=sorted(records(m),key=lambda r:(r['id'],r['view']))
        write(data,ROOT/f'{m}.quote.games.csv')
        write(list(tabulate(m,data)),ROOT/f'{m}.quote.panels.csv')
