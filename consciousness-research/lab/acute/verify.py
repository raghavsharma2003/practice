"""Verify analytic results in place from raw compressed records. CPU and NumPy only."""
from pathlib import Path
import json,csv,sys
from analyze import read,estimates,capabilities,gates
from match import compare
from sensitivity import inspect
from deletion import yield_stats,test

def table(rows,path):
    with path.open() as f:
        for a,r in zip(csv.DictReader(f),rows,strict=True):
            assert a.keys()==r.keys()
            for k in a:
                if isinstance(r[k],str):assert a[k]==r[k]
                else:assert abs(float(a[k])-r[k])<1e-8,(k,a[k],r[k])

def verify(folder,other,lock,m):
    spec=json.loads(lock.read_text())[m]
    trials,checks=read(folder,lock,m)
    contrasts=list(estimates(trials,spec,m))
    tasks=list(capabilities(checks))
    decision=gates(contrasts,tasks,spec)
    for data,k in [(trials,'trials'),(checks,'tasks'),(contrasts,'estimates'),
                   (tasks,'ability'),(inspect(folder,m,spec),'sensitivity'),(yield_stats(folder,lock,m),'deletion')]:
        table(data,folder/(m+'.'+k+'.csv'))
    print(m,'pass' if all(decision.values()) else 'failed gates '+str([k for k,v in decision.items() if not v]))
    if other is not None:
        assert compare(folder,other,m)
    return decision

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Run with assertions enabled')
    home=Path(__file__).resolve().parent
    test()
    for m in sys.argv[1:] or ['H','R']:
        verify(home/'outputs'/'primary',home/'outputs'/'replica',home/'SPEC.json',m)
    assert 'torch' not in sys.modules
    print('Complete. A verified comparison may have failed its scientific thresholds.')
