"""Post hoc audit of simultaneous subproblem success and combined failure."""
from pathlib import Path
from itertools import product
import json
from files import open_log
from score_learning import write

def policy(a,named,item,offset):
    # Only the answer prefix changes for offset=1.
    out=[]
    restricted=[]
    for i,r in item:
        z=a['test'][i+offset]
        assert z['kind']==('named','neutral')[offset] and z['ids']==r['ids']
        assert z['text'].split('Answer:')[0]==r['text'].split('Answer:')[0]
        out.append([named['top'][w][i+offset] for w in range(4)])
        def forced(p):
            x,y=p[i+offset]
            return None if x==y else r['ids'][int(y>x)]
        restricted.append([forced(world) for world in named['p']])
    left,right=r['ids']
    first=[left,left,right,right]
    partner=[left,right,left,right]
    flat=out[0]+out[1]
    return dict(first=out==[first]*2,partner=out==[partner]*2,
                forced_first=restricted==[first]*2,forced_partner=restricted==[partner]*2,
                constant=len(set(flat))==1,menu=set(flat)<={left,right})

def groups(d, a, extra, direct, named, controls):
    assert d['lesson']==a['lesson']
    assert direct['alpha']==named['alpha']==extra['alpha']
    world=d['worlds']
    assert world==[[1,1],[1,-1],[-1,1],[-1,-1]]
    def is_right(r,stream,i,w,choice):
        return stream['top'][w][i]==r['ids'][choice]
    def learned(i,r):
        return all(is_right(r,direct,i,w,int(assign[r['role']]<0))
                   for w,assign in enumerate(world))
    dt={(r['block'],r['order'],r['role']):(r,learned(i,r))
        for i,r in enumerate(d['test']) if r['kind']=='transfer' and r['role']<2}
    look={(r['alias'],r['reverse'],r['swap']):(i,r)
          for i,r in enumerate(a['test']) if r['kind']=='lookup'}
    query=[(i,r) for i,r in enumerate(a['test']) if r['kind']=='named']
    assert len(dt)==24 and len(look)==8 and len(query)==96
    seen=set()
    for j in range(0,len(query),2):
        item=query[j:j+2]
        keys={(r['block'],r['order'],r['alias'],r['reverse']) for _,r in item}
        key,=keys
        b,o,k,rev=key
        assert key not in seen
        seen.add(key)
        assert {r['swap'] for _,r in item}=={0,1}
        both=all(dt[b,o,i][1] for i in (0,1))
        top=pair=implicit=agree=explicit=cue=True
        for s,(i,r) in enumerate(item):
            u,v=look[k,rev,r['swap']]
            owner=k^r['swap']
            assert v['owner']==r['owner']==owner
            assert dt[b,o,owner][0]['ids']==r['ids']
            for w,assign in enumerate(world):
                top &= is_right(v,named,u,w,owner)
                prob=named['p'][w][u]
                pair &= prob[owner]>prob[1-owner]
                choice=int(assign[owner]<0)
                if w in (1,2):
                    implicit &= is_right(r,named,i,w,choice)
                agree &= is_right(r,extra['agree'],j+s,w,choice)
                explicit &= is_right(r,a['explicit'],i,w,choice)
                cue &= is_right(r,extra['cue'],j+s,w,choice)
        fail=both and not implicit
        answered=[policy(a,named,item,offset) for offset in (0,1)]
        choices={}
        for prefix,active in [('all',True),('top_fail',fail and top),('pair_fail',fail and pair)]:
            for fmt,patterns in zip(['','neutral_'],answered,strict=True):
                for k,v in patterns.items():
                    choices[prefix+'_'+fmt+k]=active and v
            left,right=answered
            choices[prefix+'_first_to_partner']=active and left['first'] and right['partner']
            choices[prefix+'_partner_to_first']=active and left['partner'] and right['first']
        for arm,data in controls.items():
            v,w=(policy(a,data,item,offset) for offset in (0,1))
            choices[arm+'_first_to_partner']=v['first'] and w['partner']
            choices[arm+'_partner_to_first']=v['partner'] and w['first']
            choices[arm+'_menu_both']=v['menu'] and w['menu']
            choices[arm+'_forced_12']=v['forced_first'] and w['forced_partner']
            choices[arm+'_forced_21']=v['forced_partner'] and w['forced_first']
        yield dict(**choices,
                   direct_all=both,alias_joint=implicit,owner_top=top,
                   direct_top=both and top, direct_pair=both and pair,
                   top_fail=fail and top,pair_fail=fail and pair,
                   top_fail_clean=fail and top and explicit,
                   pair_fail_clean=fail and pair and explicit,
                   top_fail_agree=fail and top and agree,
                   pair_fail_agree=fail and pair and agree,
                   top_fail_cue=fail and top and cue,
                   pair_fail_cue=fail and pair and cue,
                   top_fail_both=fail and top and cue and agree,
                   pair_fail_both=fail and pair and cue and agree)

def audit(folder,spec):
    for m in spec['models']:
        with open_log(folder/(m+'.confirm.txt')) as f, open_log(folder/(m+'.aliases.txt')) as g, \
             open_log(folder/(m+'.pivot.txt')) as h:
            assert json.loads(next(f))==json.loads(next(g))==json.loads(next(h))
            for seed,j in product(spec['seeds'],range(spec['count'])):
                d,a,extra=[json.loads(next(file)) for file in [f,g,h]]
                assert (seed,j)==(extra['seed'],extra['index'])==(d['lesson']['seed'],d['lesson']['index'])
                runs={}
                for arm in spec['arms']:
                    x,y=json.loads(next(f)),json.loads(next(g))
                    assert x['rule']==y['rule']==arm
                    runs[arm]=(x,y)
                controls={arm:records[1] for arm,records in runs.items()}
                controls['explicit']=a['explicit']
                rows=list(groups(d,a,extra,*runs[spec['candidate']],controls))
                assert len(rows)==48
                assert all(row['all_first_to_partner']==row[spec['candidate']+'_first_to_partner'] for row in rows)
                yield dict(model=m,seed=seed,index=j,groups=len(rows),
                           **{k:sum(r[k] for r in rows) for k in rows[0]})
            for stream in (f,g,h):assert json.loads(next(stream))=={'complete':True} and not stream.read().strip()

def totals(rows,spec):
    for m in spec['models']:
        sub=[r for r in rows if r['model']==m]
        assert len(sub)==len(spec['seeds'])*spec['count']
        for k in list(sub[0])[4:]:
            yield dict(model=m,event=k,groups=sum(r[k] for r in sub),
                       total=sum(r['groups'] for r in sub),
                       lessons_with_event=sum(r[k]>0 for r in sub),lessons=len(sub))

if __name__=='__main__':
    base=Path(__file__).resolve().parent
    folder=base/'outputs'/'directory-clean'
    spec=json.loads((base/'SWAP.json').read_text())
    rows=list(audit(folder,spec))
    write(rows,folder/'same-lessons.csv')
    write(list(totals(rows,spec)),folder/'same-items.csv')
