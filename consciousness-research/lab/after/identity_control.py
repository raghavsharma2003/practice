"""An existing ridge run is a diagonal-neighborhood ablation up to global step size."""
from pathlib import Path
import torch
from competitive import local_update
from inspect_grid import parse

def test():
    torch.manual_seed(171)
    n=12
    a=torch.randn(n,25,dtype=torch.float64)
    d=torch.eye(n,dtype=torch.float64)
    s=torch.sign(torch.randn(4,n,dtype=torch.float64))
    g=torch.randn(n,dtype=torch.float64)
    def dense(rule):
        (u,v),=local_update([(a,d)],g,s,rule)
        return v.transpose(1,2)@u
    torch.testing.assert_close(dense('project:0.95:equal'),.05*dense('ridge:0.1:equal'),rtol=1e-11,atol=1e-12)
    print('PASS, exactly orthogonal output responses give the scaled ridge write')

def table():
    rows=list(parse(Path('outputs/competition/means.csv')))
    for m in 'HR':
        g={r['rule']:r for r in rows if r['site']=='routing' and r['band']=='late' and r['model']==m}
        for rule in ['project:0.95:equal','ridge:0.1:equal','local:0.95:equal','project:0.95:ce']:
            r=g[rule]
            assert r['eligible']
            print(m,rule,*(f'{r[k]:.4f}' for k in ['leak','partner','joint','own1','own2','recall']))

if __name__=='__main__':
    test()
    table()
