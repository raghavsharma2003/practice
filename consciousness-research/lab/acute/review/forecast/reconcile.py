"""Compare independently reconstructed self/name histories to all raw arms."""
from pathlib import Path
import sys,csv

def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))

primary=[]
for m in 'RH':
    for row in read(Path('review/forecast')/m/'responses.csv'):
        if row['scale']=='raw' and row['arm']!='clean':
            primary.append(dict(row,model=m))
audit=read(Path(sys.argv[1])/'forecast_origin.csv')
def key(row):return row['model'],row['arm'],int(row['seed'])
assert len({key(row) for row in audit})==len({key(row) for row in primary})==132
for a,b in zip(sorted(primary,key=key),sorted(audit,key=key),strict=True):
    assert key(a)==key(b)
    for k in ('self','named','hist_diff'):
        assert float(a[k])==float(b[k]),(key(a),k)
print('PASS 132 independent raw arms, 396 rates and differences')
