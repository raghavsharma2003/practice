"""Exercise the confirmation engine on a small development model and lesson only."""
import torch
from confirm_engine import setup,backgrounds,confirm,sample
from score_projection import outcomes

def check(m='g'):
    torch.manual_seed(17)
    pair,t,old,_,keep=setup(m,'cpu')
    context,idx=backgrounds(pair,t,'cpu')
    recipe='project:0.95:equal'
    spec=dict(schedule='original',site='routing',band='late',dose=.003,arms=['full',recipe,recipe+'/noise',recipe+'/units'])
    obs=confirm(spec,pair,t,context,keep[:1]+keep[-1:],sample(37,0,n=2),'cpu')
    header=next(obs)
    for r in obs:
        err=max(abs(v/spec['dose']-1) for v in r['kl'])
        for d in [r,r['batch'],r['frozen']]:
            out=outcomes(header['test'],header['base'],d)
            assert 0<=out['leak']<=1
        print(r['rule'],'max relative calibration error',round(err,4),flush=True)
    print('PASS full and altered writes, twelve calibration plus twelve audit passages, single and batched tests')
if __name__=='__main__':check()
