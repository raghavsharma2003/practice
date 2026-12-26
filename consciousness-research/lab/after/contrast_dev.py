"""Discovery contrast identified in reversal data, fixed before held-out inference."""
import sys,json,numpy as np
from pathlib import Path

def describe(d):
    def units(arm,rel):
        a=d['arms'][arm]
        pick=lambda r:r['kind']=='evidence' and r['relevant']==rel
        x=np.array([v['raw'][1] for r,v in zip(d['rows'],a['values'],strict=True) if pick(r)])
        return np.diff(x.reshape((-1,4,2)),axis=2).mean((1,2))
    for rel in (0,1):
        delta=units('acute-up',rel)-units('acute-down',rel)
        print(['venues','capitals'][rel],f'{delta.mean():+.6f}',np.round(delta,4))
if __name__=='__main__':
    for f in sys.argv[1:]:
        print(Path(f).name)
        describe(json.loads(Path(f).read_text()))
