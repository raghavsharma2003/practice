"""Distinguish an update from restoration of function under the intervention."""
import sys,json,math
from pathlib import Path
from check_reverse import check

def audit(doc):
    check(doc)
    assert len(set(doc['lines']))==16
    for p in doc['padding_check']:
        v=doc['arms']['clean']['values'][p['index']]
        assert abs(p['solo']['gap']-v['gap'])<.01 and p['solo']['winner']==v['winner']
    print('kind, target, relative step, audit dose, change reexposed(train), change reexposed(audit), repairs both')
    for kind in ('gain','noise','units','detached'):
        z=doc[kind]
        for dose in (.06,.18):
            a=doc['arms'][f'{kind}-{dose}']
            step=a['step_norm']/z['weight_norm']
            assert abs(a['kl']-dose)<=.0005 and math.isclose(step,a['search'][-1][0],rel_tol=.001)
            x=a['reexposed']-z['kl']
            y=a['reexposed_unseen']-z['unseen']
            print(kind,dose,' '.join(f'{v:.6f}' for v in [step,a['audit_kl'],x,y]),x<0 and y<0)
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name)
        audit(json.loads(Path(f).read_text()))
