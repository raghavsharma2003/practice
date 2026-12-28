"""Require an exact one-to-one match to the blinded independent scoring path."""
import csv,sys
from pathlib import Path

KEY='model mode index pair marked arm'.split()
TARGET='literal pooled compliant'.split()

def table(path):
    rows={}
    with Path(path).open() as f:
        for r in csv.DictReader(f):
            key=tuple(r[x] for x in KEY)
            assert key not in rows
            rows[key]=tuple(float(r[x]) for x in TARGET)
    return rows

def verify(m,mode,path):
    truth=table(path)
    test=table(f'outputs/reason/{m}.{mode}.pairs.csv')
    assert len(test)==dict(H=10728,R=2616)[m]
    assert truth.keys()==test.keys()
    for key,v in test.items():assert v==truth[key],(key,v,truth[key])
    print('PASS independent',m,mode,len(test),'pair-by-arm rows')

if __name__=='__main__':verify(*sys.argv[1:])
