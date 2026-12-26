"""Offline CPU verification of archived outputs. No model downloads or cloud accounts."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv,sys,gzip,hashlib,json
from pathlib import Path
from confirm_stats import parse,estimates,verify
from reconcile import main as reconcile
from compare_confirm import compare,diff

def archive_digest(path):
    with gzip.open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main(path,lock):
    raw=lock.read_bytes()
    spec=json.loads(raw)
    assert spec['locked'] is True
    sha=hashlib.sha256(raw).hexdigest()
    rows=[r for m in spec['models'] for r in parse(path/(m+'.confirm.txt'),m,spec,sha)]
    stats=list(estimates(rows,spec))
    for data,filename in [(stats,'intervals.csv'),(rows,'confirm-lessons.csv')]:
        with (path/filename).open() as f:
            for original,computed in zip(csv.DictReader(f),data,strict=True):
                assert original.keys()==computed.keys()
                for k,v in computed.items():
                    if isinstance(v,str):assert original[k]==v
                    else:assert abs(float(original[k])-v)<1e-7,(k,v,original[k])
    decisions=list(verify(rows,stats,spec))
    print('All numerical gates met:',all(decisions))
    for m in spec['models']:
        for r in stats:
            if r['model']==m and r['policy']=='single' and r['reference'] in spec['comparators'] and r['measure']=='leak':
                print(m,r['reference'],'reduction and simultaneous bounds',*[f"{r[k]:.4f}" for k in ('estimate','sim_low','sim_high')])
    return all(decisions)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run without -O so that all input checks execute')
    base=Path(__file__).resolve().parent
    primary,repeat=[base/'outputs'/k for k in ('confirm','clean')]
    for m in 'HR':
        compare(primary,repeat,m)
        name=m+'.confirm.txt.gz'
        assert archive_digest(primary/name)==archive_digest(repeat/name)
    diff(primary,repeat)
    assert main(primary,base/'LOCK.json') and main(repeat,base/'LOCK.json')
    reconcile(primary,base/'review')
    if '--swapped' in sys.argv:
        print('Post-confirmation neutral panel exchange')
        main(base/'outputs'/'swapped',base/'SWAP.json')
    assert 'torch' not in sys.modules
    print('Archived primary, replay and independent metric tables verified')
