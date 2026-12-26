"""Audit replays and cross the serial task with the original condition-blind codes."""
import csv,gzip,json,sys
from pathlib import Path
import numpy as np
from analyze import write
from serial import ok,merit,VARIANTS

def check(path,original=None):
    def read(p):return gzip.open(p,'rt') if p.suffix=='.gz' else p.open()
    with read(path) as f:
        header=json.loads(next(f))
        rows=header['rows']
        spec=header['spec']
        if original is not None:
            with read(original) as g:h,*old=map(json.loads,g)
            assert h=={k:v for k,v in header.items() if k!='width'}
            assert old.pop()==dict(complete=True)
            assert len(old)==1+len(spec['arms'])
        out=[]
        for j,arm in enumerate([None]+spec['arms']):
            rec=json.loads(next(f))
            if original is not None:
                a=old[j]['answers']
                assert rec['first']==[a['ids'][v][0] for v in a['indices']['raw']]
            assert rec['arm']==arm
            if j==0:
                assert list(rec['cases'])==list(VARIANTS)
                best=max(VARIANTS,key=lambda s:merit(rows,rec['cases'][s]))
                print('clean (min joint, joint, minimum component, pooled)')
                for k,pair in rec['cases'].items():print(k,np.round(merit(rows,pair),4))
                print('winner',best)
            else:assert list(rec['cases'])==[best]
            assert rec['style']==best
            for pair in rec['cases'].values():
                assert np.max(np.abs(pair[0]['change']))==0
                assert np.min(pair[1]['change'])>0
            out.append(ok(rows,rec['cases'][best]))
        assert json.loads(next(f))==dict(complete=True) and not f.read().strip()
    print('PASS fork identity, donor shifts',len(out))
    return out

if __name__=='__main__':
    if len(sys.argv)==2:check(Path(sys.argv[1]))
    else:
        from fork_stats import records,core,score
        m=sys.argv[1]
        folder=Path('outputs/fork')
        labels=Path('review/fork')/m
        perf=check(folder/(m+'.serial.txt.gz'),folder/(m+'.fork.txt.gz'))
        data=list(records(folder,m,Path(sys.argv[2])))
        components=[]
        for row in data:
            o=perf[row['k']]
            row['ok']['joint']=o.all((0,1))
            if row['scale']=='raw':
                for role,ix in [('self',slice(None,None,2)),('name',slice(1,None,2))]:
                    comp={p+extra:o[k,j,ix].mean() for j,p in enumerate(('read','number','add'))
                          for k,extra in enumerate(('','_swap'))}
                    components.append(dict(**core(row),role=role,**comp,joint=o[:,:,ix].all((0,1)).mean()))
        write(components,folder/(m+'.serial.csv'))
        print(components[:2])
        if (labels/'0.txt').exists():write(list(score(data,m,labels)),labels/'serial.csv')
