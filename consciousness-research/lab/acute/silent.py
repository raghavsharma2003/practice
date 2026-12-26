"""Direct, unprompted-intermediate reasoning on the untouched transfer questions."""
import sys
import numpy as np
from pathlib import Path
from collections import defaultdict
from story_tables import load,labels,metrics,clean,pulse,bootstrap,write
from binding_stats import grid_scores
from keygrid import compile_grid
from model import tokenizer

def read_grid(t,rows,records,compiler=compile_grid):
    assert len(records)==32 and len(rows)==1536
    table={k:defaultdict(list) for k in [clean,pulse]}
    for j,rec in enumerate(records):
        assert rec['offset']==48*(j%16)
        panel=rows[j*48:j*48+48]
        assert [r['source_index'] for r in panel]==list(range(j*48,j*48+48))
        grid=compiler(t,panel)
        for arm,q in zip([clean,pulse],rec['grids'],strict=True):
            x=grid_scores(grid,q['results'])
            for k,values in x.items():table[arm][k].extend(values)
            for program,trial in zip(grid,q['results'],strict=True):
                correct=np.array(program['targets'])[:,0]==np.array(trial['top'])
                for name,v in [('self',correct[::2]),('name',correct[1::2])]:
                    key=program['test'][0]+'_'+name
                    table[arm][key].append(v)
    out={}
    for arm,cols in table.items():
        out[arm]={}
        for key,arr in cols.items():
            x=np.array(arr)
            if x.ndim==2:
                # Each group of tasks from one 48-row batch contains 24 pairs.
                x=x.reshape(32,-1,24).mean(1).reshape(-1)
            assert x.shape==(768,)
            out[arm][key]=x
    return out

def summarize(grid,keep,out=None):
    from topic_counts import counts
    draws=counts(bootstrap('transfer'))
    for label,mask in [('all',np.ones(768,bool)),('eligible',keep)]:
        if mask is None:continue
        cells=[]
        den=draws@mask.reshape(48,16).sum(1)
        good=den>0
        if not good.any():continue
        for arm,g in grid.items():
            if out is not None:
                extra=out[arm]
                g=dict(g)
                g['history_compose']=extra['joint']*g['compose_context_joint']
                g['history_read_color_compose']=g['history_compose']*g['read_context_joint']*g['color_context_joint']
                g['history_all']=g['history_read_color_compose']*g['fixed_context_joint']*g['personal_context_joint']
            for key,v in g.items():
                cells.append((dict(scope=label,arm=arm[0],term=key),v))
                if arm==pulse and key in grid[clean]:
                    cells.append((dict(scope=label,arm='delta',term=key),v-grid[clean][key]))
        for j in range(0,len(cells),24):
            part=cells[j:j+24]
            a=np.stack([(x*mask).reshape(48,16).sum(1) for r,x in part],1)
            lo,hi,adj=np.quantile((draws[good]@a)/den[good,None],[.025,.975,.025/16],axis=0)
            for i,(r,v) in enumerate(part):
                yield dict(**r,n=int(mask.sum()),mean=v[mask].mean(),low=lo[i],high=hi[i],lower16=adj[i],zero_draws=int((~good).sum()))

def meets(table):
    vals={(r['arm'],r['term']):r for r in table if r['scope']=='all'}
    for task in ['read','color','compose','fixed']:
        for role in ['self','name']:
            k=task+'_'+role
            x,y=vals['clean',k],vals['delta',k]
            yield k,x['mean']>=.80 and y['mean']>=-.05-1e-10 and y['lower16']>-.05

def test():
    grid={k:{q+'_'+r:np.ones(768) for q in ['read','color','compose','fixed'] for r in ['self','name']}
          for k in [clean,pulse]}
    keep=np.arange(768)%3==0
    assert all(dict(meets(list(summarize(grid,keep)))).values())
    grid[pulse]['compose_self'][:32]=0
    s=list(summarize(grid,keep))
    x=next(r for r in s if r['arm']=='delta' and r['scope']=='all' and r['term']=='compose_self')
    assert x['mean']>-.05 and x['lower16']<-.05 and sum(dict(meets(s)).values())==7
    # Deliberately lose just one of the 4 crossed responses in one role in the second half.
    def dummy(_,panel):
        return [dict(test=['compose',x,y],targets=[[7,8],[8,7]]*24) for x in range(2) for y in range(2)]
    rows=[dict(source_index=i) for i in range(1536)]
    records=[]
    for block in range(32):
        trials=[]
        for j in range(2):
            parts=[]
            for k,g in enumerate(dummy(None,None)):
                targets=np.array(g['targets'])
                side=np.zeros(48,int)
                if block==18 and j==1 and k==1:side[13]=1
                winner=targets[np.arange(48),side]
                probs=np.where(targets==winner[:,None],.80,.03)
                parts.append(dict(test=g['test'],top=winner.tolist(),logp=np.log(probs).tolist()))
            trials.append(dict(results=parts))
        records.append(dict(offset=48*(block%16),grids=trials))
    v=read_grid(None,rows,records,dummy)
    i=18*24+6
    assert v[pulse]['compose_name'][i]==.75 and v[pulse]['compose_context_joint'][i]==0
    assert v[pulse]['compose_context'][i]==.875 and v[pulse]['compose_self'].min()==1
    assert v[clean]['compose_context_joint'].sum()==768 and v[pulse]['compose_context_joint'].sum()==767
    print('PASS point estimate versus clustered preservation, second-half role assignment')

if __name__=='__main__':
    m=sys.argv[1]
    if m=='test':test()
    else:
        dest=Path('outputs/transfer')
        extra={}
        rows,a,y,amount,kl=load(m,dest,extra)
        grid=read_grid(tokenizer(m,1),rows,extra['grids'])
        keep=out=None
        if sys.argv[2:] and sys.argv[2]=='score':
            dest=Path('review/transfer')/m
            keep,index=labels(a,dest,m,'score',None)
            if keep.any():out=metrics(rows,a,y,keep,index)
        s=list(summarize(grid,keep,out))
        write(s,dest/(m+'.puzzle.csv'))
        print(m,dict(meets(s)))
