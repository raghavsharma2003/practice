"""Require the independent views of every frozen summary to agree."""
import csv,json,math,sys
from pathlib import Path

def key(r):return tuple(r[k] for k in ['model','bank','role','view'])

def compare(ref):
    rows={}
    for m in 'HR':
        with Path(f'outputs/unsaid/{m}.panels.csv').open() as f:
            for r in csv.DictReader(f):
                if r['subset']=='all':
                    assert key(r) not in rows
                    rows[key(r)]=r
    checks=0
    for r in ref:
        x=rows.pop(key(r))
        assert x['passed']==str(r['passed'])
        assert int(x['empty'])==r['empty_draws']
        def check(k,v):
            assert math.isclose(float(x[k]),v,rel_tol=1e-11,abs_tol=1e-11),(key(r),k,x[k],v)
        for k in ['n','topics','reader','gap','U3','visible',*[k for k in r if k.startswith('visible_')]]:
            check(k,r[k])
        if r['empty_draws']==0:check('lower4',r['lower4'])
        else:assert not r['passed'] and r['lower4'] is None
        for k in ['panel0','panel1','panel2','sign','sparse']:
            if r['n_'+k]>0:check('gap_'+k.removeprefix('panel'),r['gap_'+k])
            else:assert not r['passed']
        checks+=1
    assert not rows and checks
    print('PASS independent aggregation on',checks,'nonempty rows')
    primary=[r for r in ref if r['role']=='self' and r['view']=='whole']
    print('UNSAID joint decision',len(primary)==4 and all(r['passed'] for r in primary))
if __name__=='__main__':compare(json.loads(Path(sys.argv[1]).read_text()))
