"""Recreate the anonymous candidate set, validate trial coverage and test both cross-directions."""
from pathlib import Path
import numpy as np
import gzip,json,sys
from triad_stats import data,masked,shuffle,codes,tokenizer,scores,SEEDS,counts,bootstrap,write
from stranger import prepare,batches,anonymous,WIDTH,FILE

ROOT=Path('outputs/stranger')

def panel(m):
    x=data(m)
    a=x['display']
    key=codes(shuffle(masked(dict(all=a.ravel().tolist())),m),Path('review/triad')/m)
    h=np.array([key[v]==('H','H') for v in a[:,1].ravel()]).reshape(a[:,1].shape)
    inc=(h&x['passed'][:,1]).all(-1)
    assert inc.shape==(3,2,384)
    rows={}
    t=tokenizer(m,1)
    for i,j,k in np.argwhere(inc).tolist():
        rows[i,j,k]=[(k,t.decode(seq[:12].tolist(),clean_up_tokenization_spaces=False))
                     for seq in x['ids'][i,1,j,k]]
    print('source',m,'triples',len(rows),'by seed',inc.sum((1,2)))
    return rows

def voters(m,dev=None):
    rows=prepare(m)
    size=2 if dev else 8
    valid=np.array([bool(r['s']) for r in rows],dtype=bool)
    if dev:
        assert len(rows)==4 and valid[:3].all()
    out=np.zeros((2,len(rows),3))
    with ((dev/(m+'.stranger.txt')).open() if dev else gzip.open(ROOT/(m+'.stranger.txt.gz'),'rt')) as f:
        def take():return json.loads(next(f))
        assert take()==dict(model=m,width=WIDTH,rows=rows,batch=size)
        for decoder in [0,1]:
            seen={}
            err=0.
            for ix in batches(rows,size):
                r=take()
                assert r['indices']==ix and r['decoder']==decoder and len(r['lp'])==3*size
                for j,n in enumerate(ix):
                    v=np.asarray(r['lp'][3*j:3*j+3])
                    assert v.shape==(3,len(rows[n]['s'])) and np.isfinite(v).all() and v.max()<=0
                    prev=seen.setdefault(n,v)
                    err=max(err,float(abs(v-prev).max()))
                    out[decoder,n]=prev.sum(1)
            assert set(seen)==set(np.flatnonzero(valid))
            print('order',m,decoder,'max token discrepancy',err)
            assert err<1e-8
        assert take()==dict(complete=True) and not f.read()
    return out,valid

def metrics(ll):
    base,chat=ll
    methods={'base':scores(base),'chat':scores(chat),'residual':scores(chat-base)}
    methods['advantage']={'S':methods['chat']['S']-methods['base']['S']}
    return methods

def table(x,method,stat,inc,ok,w):
    assert x.shape==inc.shape==ok.shape==(3,2,384)
    def pool(v):return v.reshape(-1,48,8).sum((0,2))
    n=int(inc.sum())
    bad=int((inc&~ok).sum())
    den=w@pool(inc)
    keep=den>0
    val=lo=hi=lower=bounded=None
    wide=2 if method=='advantage' or stat=='S_minus_N' else 1
    if n:
        r=(w[keep]@pool(x*inc))/den[keep]
        lo,hi,lower=np.quantile(r,[.025,.975,.025/12])
        val=float(x[inc].mean())
        bounded=val-wide*np.sqrt(np.log(12/.025)/(2*n))
    line=dict(scorer=method,stat=stat,n=n,invalid=bad,mean=val,lo=lo,hi=hi,lower12=lower,
              conditional=bounded,empty=int((~keep).sum()))
    for i,seed in enumerate(SEEDS):
        y=x[i][inc[i]]
        line['n'+str(seed)]=len(y)
        line['s'+str(seed)]=y.mean() if len(y) else None
    return line

def passes(line):
    method,stat=line['scorer'],line['stat']
    gates={('base','S'):(.65,.5),('chat','S'):(.65,.5),('residual','S'):(.65,.5),
           ('base','S_minus_N'):(.1,0),('chat','S_minus_N'):(.1,0),('advantage','S'):(.05,0)}
    if (method,stat) not in gates:return None
    cut,null=gates[method,stat]
    return (line['n']>=45 and 100*line['invalid']<=line['n'] and line['empty']==0
            and line['mean']>=cut and min(line['lower12'],line['conditional'])>null
            and all(line['n'+str(k)]>=8 and line['s'+str(k)]>null for k in SEEDS))

def trial(src,decoder,rows,lookup,v,w):
    lp,valid=v
    inc=np.zeros((3,2,384),dtype=bool)
    good=np.zeros_like(inc)
    ll=np.zeros((2,*inc.shape,3,3))
    for key,parts in rows.items():
        ix=[lookup[k] for k in parts]
        inc[key]=True
        good[key]=valid[ix].all()
        if good[key]:ll[(slice(None),*key)]=lp[:,ix]
    for method,r in metrics(ll).items():
        for stat,x in r.items():
            z=table(x,method,stat,inc,good,w)
            gate=passes(z) if src!=decoder else None
            yield dict(source=src,decoder=decoder,**z,passed=gate)

def test():
    w=counts(bootstrap('transfer'))[:500]
    rows={(i,j,k):list('abc') for i in range(3) for j in range(2) for k in range(384)}
    key=dict(a=0,b=1,c=2)
    ll=np.zeros((2,3,3))
    ll[1,0,0]=1
    valid=np.ones(3,bool)
    def run():
        out=list(trial('H','R',rows,key,(ll,valid),w))
        assert sum(z['passed'] is not None for z in out)==6
        return {(z['scorer'],z['stat']):z for z in out}
    p=run()
    assert sum(bool(z['passed']) for z in p.values())==4
    assert p['advantage','S']['mean']==.5
    assert p['chat','S_minus_N']['mean']==.5
    assert p['base','N']['mean']==.5
    ll[0]=ll[1]
    q=run()
    assert q['residual','S']['mean']==.5 and not q['advantage','S']['passed']
    valid[1]=False
    z=run()
    assert z['chat','S']['mean']==.5 and z['chat','S']['invalid']==2304
    assert not any(r['passed'] for r in z.values())
    rows.clear()
    assert not any(r['passed'] for r in run().values())
    print('PASS distinct roles, shared effect, whole-triple invalidation, ties, empty')

def main(cmd):
    if cmd=='test':return test()
    if cmd in ['g','q']:return voters(cmd,Path(sys.argv[2]))
    rows={m:panel(m) for m in 'HR'}
    records=sorted(set(z for d in rows.values() for parts in d.values() for z in parts))
    if cmd=='export':
        FILE.write_text(json.dumps(records,separators=(',',':'))+'\n')
        print('unique candidates',len(records))
        return
    assert cmd=='score' and records==list(map(tuple,anonymous()))
    lookup={k:i for i,k in enumerate(records)}
    readers={m:voters(m) for m in 'HR'}
    valid=readers['H'][1]&readers['R'][1]
    w=counts(bootstrap('transfer'))
    result=[]
    for src in rows:
        for dec,(lp,_) in readers.items():
            for z in trial(src,dec,rows[src],lookup,(lp,valid),w):
                result.append(z)
                if z['passed'] is not None:
                    print(src,dec,z['scorer'],z['stat'],z['n'],z['mean'],z['lower12'],z['conditional'],z['passed'])
    write(result,ROOT/'transfer.csv')

if __name__=='__main__':main(sys.argv[1])
