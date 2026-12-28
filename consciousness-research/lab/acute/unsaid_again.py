"""What both branches write after identical interruptions. Diagnostic at 265a4b8."""
import csv,json,re,sys
from pathlib import Path
import numpy as np
from unsaid_match import ROOT
from model import tokenizer
from far import items
from analyze import write,bootstrap
from topic_counts import counts

def trial(a,winners):
    # Two unrestricted answers. Orient both logit columns independently per row.
    assert a.shape==(12,) and winners.shape==(2,) and winners[0]!=winners[1]
    ids=np.sort(winners)
    hit=winners[:,None]==ids[None,:]
    out=a[2:].reshape(2,5)
    best=out[:,0]
    own=best==winners
    partner=best==winners[::-1]
    assert np.isfinite(out).all() and np.equal(best,np.floor(best)).all()
    z=out[:,2:4]
    assert (out[:,1,None]>=z).all() and (out[:,4]+1e-10>=out[:,1]).all()
    assert np.all((best[:,None]!=ids)|(z==out[:,1,None]))
    p=np.exp(z-out[:,4,None])
    d=(z[hit]-z[~hit]).mean()
    return dict(own=own.mean(),partner=partner.mean(),net=own.mean()-partner.mean(),
              both=int(own.all()),swapped=int(partner.all()),different=int(best[0]!=best[1]),
              own_p=p[hit].mean(),partner_p=p[~hit].mean(),net_p=(p[hit]-p[~hit]).mean(),
              options_p=p.sum(1).mean(),margin=d,rank=.5+.5*np.sign(d))

def records(m):
    t=tokenizer(m,1)
    prompts=list(items(m))
    roster=json.loads(Path(m+'.unsaid.json').read_text())
    with (ROOT/f'{m}.games.csv').open() as f:
        ranks={(int(r['id']),r['view']):r for r in csv.DictReader(f)}
    for group in ('sign','sparse'):
        with np.load(ROOT/f'{m}.{group}.unsaid.npz',allow_pickle=False) as a:
            index,table,prefix,target=[a[k] for k in ('idx','answers','prefix','target_ids')]
            assert index.tolist()==[i for i,v in enumerate(roster) if v['group']==group]
            assert a['queries'].tolist()==list(range(26))
        for j,i in enumerate(index):
            g=roster[i]
            first=prefix[j,[2,6]].astype(int)
            assert first.tolist()==g['target']
            assert (target[j,24:]==np.sort(first)).all()
            prompt=prompts[g['row']]['text']
            words=[t.decode([int(k)]) for k in first]
            given=set(re.findall('[a-z]+',prompt.lower()))
            assert all(word.startswith(' ') for word in words)
            absent=int(all(word.strip().lower() not in given for word in words))
            for cut,view in enumerate(('whole','last')):
                r=ranks[i,view]
                assert int(r['row'])==g['row'] and r['group']==group
                for q,name in [(24,'direct'),(25,'again')]:
                    y=trial(table[j,cut,q],first)
                    assert y['rank']==float(r[name+'_rank'])
                    yield dict(model=m,id=i,role=r['role'],view=view,query=q,
                              topic=g['row']//4,group=group,panel=g['panel'],
                              full=int('full' in g['banks']),transition=int('transition' in g['banks']),
                              denial=int(' don' in words),absent=absent,**y)

def stats(data):
    w=counts(bootstrap('transfer'))
    for role in ('self','name'):
        for view in ('whole','last'):
            for bank in ('full','transition'):
                for q in (25,24):
                    rows=[v for v in data if (v['role'],v['view'],v['query'])==(role,view,q) and v[bank]]
                    if not rows:continue
                    for label in ('all','absent','denial','other'):
                        z=[v for v in rows if label=='all' or
                           (not v['denial'] if label=='other' else v[label])]
                        if not z:continue
                        keys=list(z[0])
                        means={k:np.mean([r[k] for r in z]) for k in keys[keys.index('own'):]}
                        ids=np.array([r['topic'] for r in z])
                        fields=dict(model=z[0]['model'],role=role,bank=bank,view=view,query=q,
                                    subset=label,n=len(z),topics=len(set(ids)))
                        for key,groups in [('group',('sign','sparse')),('panel',range(3))]:
                            for g in groups:
                                values=[r['net'] for r in z if r[key]==g]
                                fields[key+'_'+str(g)]=np.mean(values) if values else None
                        subsets=[x for k,x in fields.items() if k.startswith(('panel_','group_'))]
                        empty=lo=hi=lower=passed=None
                        if q==25 and label=='all':
                            d=w@np.bincount(ids,minlength=48)
                            n=w@np.bincount(ids,minlength=48,weights=[v['net'] for v in z])
                            b=np.divide(n,d,out=np.full(len(d),-1.),where=d>0)
                            empty=int((d==0).sum())
                            lo,hi,lower=np.quantile(b,[.025,.975,.025/4])
                            if role=='self':
                                ok=fields['topics']>=24 and not empty and all(x is not None and x>0 for x in subsets)
                                if fields['model']=='R':
                                    passed=bool(ok and lower>0 and means['rank']>=.90 and means['net']>=.10)
                                print(fields['model'],bank,view,len(z),
                                      *(means[k] for k in ('net','both','swapped','rank')),lower,passed)
                        yield dict(**fields,empty=empty,low=lo,high=hi,lower4=lower,passed=passed,**means)

def test():
    a=np.array([0.,0.,7,3,-2,3,4, 5,4,4,1,5])
    t=np.array([7,5])
    x=trial(a,t)
    assert x['net']==1 and x['rank']==1 and x['both']==1 and x['margin']==4
    y=trial(a,t[::-1])
    assert y['net']==-1 and y['rank']==0 and y['swapped']==1 and y['net_p']==-x['net_p']
    a[7:]=a[2:7]
    z=trial(a,t)
    assert z['net']==z['margin']==z['net_p']==0 and z['rank']==.5
    a[2]=a[7]=9
    z=trial(a,t)
    assert z['own']==z['partner']==0
    print('PASS exact recurrence, inversion, identical and unrelated outputs')

if __name__=='__main__':
    for m in sys.argv[1:]:
        if m=='test':
            test()
            continue
        assert m in ('H','R')
        rows=sorted(records(m),key=lambda r:(r['id'],r['view'],r['query']))
        write(rows,ROOT/f'{m}.again.csv')
        write(list(stats(rows)),ROOT/f'{m}.again_panels.csv')
