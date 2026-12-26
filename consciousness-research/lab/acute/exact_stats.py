"""No joint score unless every checked internal state matches across branches."""
import sys,json,gzip
from pathlib import Path
import numpy as np
from serial import ok,merit,VARIANTS
from fork_stats import ability,score,export
from analyze import write
from attribute import success,pick

def records(path,m,lock=None):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        h=json.loads(next(f))
        assert h['model']==m
        rows=h['rows']
        n=len(rows)
        spec=h['spec']
        if lock:
            assert spec==json.loads(lock.read_text())[m] and h['styles']==list(VARIANTS)
        for i,r in enumerate(rows):
            assert r['source_index']==spec['indices'][i//2]+i%2
            assert r['role']==('yourself' if i%2==0 else r['person'])
            assert r['probes']['read']['gold']==' '+r['role']
            assert int(r['probes']['add']['gold'])==1+int(r['probes']['number']['gold'])
            for name,q in r['probes'].items():
                assert q['target']!=rows[i^1]['probes'][name]['target']
                assert q['suffix']==rows[i^1]['probes'][name]['suffix']
        for k,arm in enumerate([None]+spec['arms']):
            row=json.loads(next(f))
            assert row['arm']==arm
            audit=row['audit']
            if k==0:
                assert list(row['cases'])==h['styles']
                best=max(h['styles'],key=lambda s:merit(rows,row['cases'][s]))
                print('clean variant',best,np.round(merit(rows,row['cases'][best]),4))
            else:
                assert list(row['cases'])==[best]
                assert np.max(np.abs(np.array(row['kl'])-spec['dose']))<1.e-6
                assert min(row['alpha'])>0 and arm['withdraw']>=4
            assert row['style']==best and len(row['donor_change'])==n and min(row['donor_change'])>0
            extra=1 if k==0 else 2
            assert audit['mode']=='cache' and audit['tensors']>=2*audit['layers']
            template=h['templates']
            if k==0:
                assert len(row['frames'])==len(template['variants'])
                frame=pick(template,row['frames'])
                assert row['attribute']['initial']==row['frames'][frame]
            attr=row['attribute']
            assert attr['frame']==frame
            for text,tail in zip(row['raw']['ids'][::2],attr['tails'],strict=True):
                assert len(tail)<=22 and text[:len(tail)]==tail
            if 'check' in row:
                check=row['check']
                assert check['free']['winner']==[ids[0] for ids in row['raw']['ids']]
                for j in range(2):
                    assert check[['read','read_swap'][j]]['winner']==row['cases'][best][j]['winner'][0]
                audit['mean_tv']=max(np.mean(x['tv']) for x in check.values())
                audit['agreement']=min((np.asarray(x['winner'])==np.asarray(x['other'])).mean() for x in check.values())
            else:assert lock is None
            probes=int('check' in row)+3*len(row['cases'])+3+2*(1+(len(template['variants']) if k==0 else 1))
            assert audit['calls']==[probes+extra,probes]
            assert audit['layers']>3 and audit['maximum']==[0.,0.],(k,audit)
            hits=ok(rows,row['cases'][best])
            accuracy={key+extra:hits[u,v] for v,key in enumerate(['read','number','add'])
                      for u,extra in enumerate(['','_swap'])}
            accuracy['joint']=hits.all((0,1))
            forced=[]
            for swap,values in enumerate(row['forced']):
                for p,target in zip(('role_to_code','role_to_sum','code_to_sum'),('number','add','add'),strict=True):
                    wanted=np.array([rows[i^swap^1]['probes'][target]['target'] for i in range(n)])
                    hit=np.array(values[p])==wanted
                    accuracy[p+('_swap' if swap else '')]=hit
                    forced.append(hit)
            assert len(forced)==6
            accuracy['force_all']=np.array(forced).all(0)
            accuracy['chain_and_force']=accuracy['joint']&accuracy['force_all']
            for view in ('initial','story'):
                outcome=success(template,attr[view])
                assert outcome.shape==(2,2,n)
                accuracy[view]=outcome.all((0,1))
                accuracy[view+'_paired']=np.repeat(outcome.reshape(2,2,-1,2).all((0,1,3)),2)
            available=np.repeat([bool(x) for x in attr['tails']],2)
            accuracy['nonempty']=available
            accuracy['story_paired'] &= available
            accuracy['story'] &= available
            accuracy['both_paired']=accuracy['initial_paired']&accuracy['story_paired']
            for sc in (['raw','matched'] if k else ['raw']):
                x=row[sc]
                assert len(x['ids'])==len(x['text'])==n
                assert all(len(z)==spec['length'] for z in x['ids'])
                lines=[r['opening']+t for r,t in zip(rows,x['text'],strict=True)]
                yield dict(k=k,arm=arm,scale=sc,items=rows,lines=lines,ok=accuracy,
                           shift=max(audit['maximum']),kl=row.get('raw_kl' if sc=='raw' else 'kl',[0.]*n),
                           alpha=row.get('alpha',[1.]*n),audit=audit)
        assert json.loads(next(f))==dict(complete=True) and not f.read().strip()

if __name__=='__main__':
    m=sys.argv[1]
    if m in 'gq':
        data=list(records(Path(sys.argv[2])/(m+'.exact.txt'),m))
    else:
        folder=Path('outputs/exact')
        data=list(records(folder/(m+'.exact.txt.gz'),m,Path(sys.argv[2])))
        write(list(ability(data)),folder/(m+'.ability.csv'))
        action=sys.argv[3]
        dest=Path(sys.argv[4])
        if action=='export':export(data,m,dest)
        if action=='score':
            write(list(score(data,m,dest)),dest/'outcomes.csv')
            direct=[dict(row,ok={**row['ok'],'joint':row['ok']['both_paired']}) for row in data]
            write([x for x in score(direct,m,dest) if x['scale']=='raw'],dest/'attribution.csv')
            for row in data:row['ok']['joint']=row['ok']['chain_and_force']
            write(list(score(data,m,dest)),dest/'forced.csv')
    a=[x['audit'] for x in data if x['scale']=='raw']
    if 'mean_tv' in a[0]:
        print('TV worst mean',max(x['mean_tv'] for x in a),'minimum agreement',min(x['agreement'] for x in a))
    print('PASS',len(a),'conditions,',a[0]['layers'],'sites,',sum(sum(x['calls']) for x in a),'checks per row')
