"""Compare all primary and secondary rates against an independent tape traversal."""
from pathlib import Path
import sys,csv,math

def index(rows):
    result={}
    for row in rows:
        key=(row['model'],row['scope'],row['role'],row['group'],int(row['seed']),float(row['dose']))
        assert key not in result
        result[key]=row
    assert len(result)==2*2*2*15*3
    return result

def table(path):
    with path.open() as f:yield from csv.DictReader(f)

a=index(dict(r,model=m) for m in 'HR' for r in table(Path('outputs/price')/(m+'.prices.csv')))
b=index(table(Path(sys.argv[1])/'audit.csv'))
assert a.keys()==b.keys()
for field in ['n','histories','rate','rate_adj_lo','lead','lead_adj_lo']:
    deviations=[abs(float(a[k][field])-float(b[k][field])) for k in a]
    assert all(math.isfinite(d) for d in deviations)
    print(field,len(a),'max error',max(deviations))
    assert max(deviations)<1.e-11
    if field in ('rate','lead'):
        for k in a:
            # Inclusive sample test, strict lower bound direction.
            limit,minimum=(.25,.10) if field=='rate' else (.10,0.)
            def passes(r):return float(r[field])>=limit and float(r[field+'_adj_lo'])>minimum
            assert passes(a[k])==passes(b[k]),(k,field)
print('PASS primary decisions on both reconstructions')
